"""Read-only rerun of the timed paths for the four same-API baselines."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
STUDY = ROOT / "work/same_api_100"
OUTPUT = PROJECT / "outputs/bridge-timing-audit"
sys.path[:0] = [str(ROOT), str(STUDY / "deps")]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


class TimedANN:
    def __init__(self, index):
        self.index = index
        self.seconds = 0.0
        self.calls = 0

    def search(self, *args):
        start = time.perf_counter()
        result = self.index.search(*args)
        self.seconds += time.perf_counter() - start
        self.calls += 1
        return result


def load_structures(corpus, scratch):
    """Use the study's own constructor and give its writes private destinations."""
    from benchmark.same_api_graph import EntityStructures

    original = corpus.directory
    existing = original / "relations-v2"
    manifest = json.loads((existing / "manifest.json").read_text())
    if not manifest["complete"]:
        raise RuntimeError("Incomplete stored relations")
    with sqlite3.connect(f"file:{existing / 'relations.sqlite'}?mode=ro", uri=True) as connection:
        relations = [
            relation
            for (payload,) in connection.execute("SELECT records FROM groups ORDER BY id")
            for relation in json.loads(payload)
        ]
    if len(relations) != manifest["supported_relations"]:
        raise RuntimeError("Stored relations do not match the manifest")
    scratch_directory = scratch / "relations-v2"
    scratch_directory.mkdir()
    for name in ("entity_names.json", "entity_vectors.npy", "entity_vector_progress.json"):
        shutil.copy2(existing / name, scratch_directory / name)
    if json.loads((scratch_directory / "entity_vector_progress.json").read_text())["next"] != len(json.loads((scratch_directory / "entity_names.json").read_text())):
        raise RuntimeError("Incomplete entity vectors")
    try:
        corpus.directory = scratch
        structures = EntityStructures(corpus, relations)
    finally:
        corpus.directory = original
    for entry in structures.scopes.values():
        entry["ann"] = TimedANN(entry["ann"])
    return structures


def read(path):
    return json.loads(Path(path).read_text())


def save(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=("aalcr", "medqa"), default=["aalcr", "medqa"])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--repeat-orders", action="store_true",
                        help="Also replay twice with warmed pages in the same loaded process")
    args = parser.parse_args()
    if not 1 <= args.samples <= 100:
        parser.error("--samples must be between 1 and 100")

    def no_network(event, _):
        if event == "socket.connect":
            raise RuntimeError("Network access is disabled for timing replay")

    sys.addaudithook(no_network)
    import faiss
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.same_api_common import Corpus, DenseRetriever, PromptBuilder, get_model
    from benchmark.same_api_graph import StructuredRetriever
    from benchmark.same_api_raptor import RaptorRetriever
    from benchmark.run_shared_token_experiment import sha
    from benchmark.verify_exact_bridge_recovery import configure
    from rag_base.exact_bridge_recovery import ExactBridgeRecovery
    from rag_base.bridge_retrieval import _recognize_entities
    from trag_tree import hash as entity_hash

    config = configure()
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    prior = read(PROJECT / "outputs/same-api-100/same_api_100_results.json")
    times = {(row["dataset"], row["method"]): row["serial_retrieval_replay"] for row in prior["results"]}
    old_files = {
        path: sha(path)
        for folder in ("same-api-100", "bridge-exact-recovery")
        for path in (PROJECT / "outputs" / folder).rglob("*")
        if path.is_file()
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = get_model()
    builder = PromptBuilder()
    suffix = "_repeat_orders" if args.repeat_orders else ""
    report = {
        "passed": False,
        "api_calls": 0,
        "protocol": "Warm serial retrieval, 1 thread, same model and prompt builder, rotated method order. Index setup excluded. ANN timing nested in search.",
        "datasets": [],
    }

    def timing(values):
        return {
            "mean": statistics.mean(values),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
        }

    for dataset in args.datasets:
        examples = read(STUDY / f"full_{dataset}_100_manifest.json")[:args.samples]
        with tempfile.TemporaryDirectory(prefix=f"{dataset}-audit-", dir=OUTPUT) as temporary, threadpool_limits(limits=1):
            corpus = Corpus(dataset)
            corpus.warm_dense()
            print(json.dumps({"dataset": dataset, "stage": "build_in_memory_hnsw_from_saved_vectors"}), flush=True)
            structures = load_structures(corpus, Path(temporary))
            builders = {
                "naive": DenseRetriever(corpus),
                "raptor": RaptorRetriever(corpus, corpus.directory / "raptor"),
                "tree": StructuredRetriever(structures, "tree"),
                "graph": StructuredRetriever(structures, "graph"),
            }
            record = next(x for x in config["datasets"] if x["dataset"] == dataset)
            recovery = ExactBridgeRecovery(ROOT, dataset, ROOT / Path(record["context_index"]).parent, batch_size=2)
            methods = [*builders, "recovery"]
            historical = {}
            for name in builders:
                path = ROOT / f"benchmark/results/same_api_100/{dataset}_{name}_100_same-api-100-v1.json"
                historical[name] = {row["question"]: row for row in read(path)}
            prior_recovery = read(PROJECT / "outputs/bridge-exact-recovery/full_report.json")
            recovery_file = next(row["prediction_file"] for row in prior_recovery["datasets"] if row["dataset"] == dataset and row["variant"] == "exact")
            historical["recovery"] = {row["question"]: row for row in read(recovery_file)}

            def measure(item, method):
                query = item.get("prompt", item.get("question"))
                scope = f"{item['document_category']}/{item['document_set_id']}" if dataset == "aalcr" else ""
                ann = structures.scopes.get(scope, {}).get("ann") if method in ("tree", "graph") else None
                if ann is not None:
                    ann.calls, ann.seconds = 0, 0.0
                start = time.perf_counter()
                vector = recovery.encode_query(query) if method == "recovery" else model.encode([query], normalize_embeddings=True)[0]
                encoded = time.perf_counter()
                evidence = recovery.retrieve(query, vector, scope) if method == "recovery" else builders[method].retrieve(query, vector, scope)
                searched = time.perf_counter()
                prompt, tokens = builder.build(query, evidence)
                finished = time.perf_counter()
                if not evidence.sources:
                    raise RuntimeError(f"Empty evidence for {method}")
                if any(not np.isfinite(source["similarity"]) for source in evidence.sources if "similarity" in source):
                    raise RuntimeError(f"Nonfinite returned similarity for {method}")
                sha256 = hashlib.sha256(prompt.encode()).hexdigest()
                diagnostics = evidence.diagnostics
                return {
                    "prompt_matches_answer_run": sha256 == historical[method][query]["prompt_sha256"],
                    "context_tokens": tokens,
                    "encode": encoded - start,
                    "search": searched - encoded,
                    "prompt": finished - searched,
                    "total": finished - start,
                    "ann": ann.seconds if ann is not None else 0.0,
                    "ann_calls": ann.calls if ann is not None else 0,
                    "visited_entities": diagnostics.get("visited_entities"),
                    "actual_hops": diagnostics.get("actual_hops"),
                    "fallback": diagnostics.get("fallback", diagnostics.get("used_fallback")),
                    "query_entities": len(diagnostics.get("entities", [])),
                }

            def entity_lookup_only(item):
                query = item.get("prompt", item.get("question"))
                start = time.perf_counter()
                entities = _recognize_entities(query, recovery.adapter.nlp)
                recognized = time.perf_counter()
                hits = [entity_hash.cuckoo_lookup_pair_ids(entity) for entity in entities]
                done = time.perf_counter()
                return {"recognize": recognized - start, "cuckoo": done - recognized,
                        "entity_count": len(entities), "pair_count_before_scope": sum(map(len, hits))}

            rows = {name: [] for name in methods}
            warmed = {}
            try:
                for name in methods:
                    for item in examples[:3]:
                        measure(item, name)
                for i, item in enumerate(examples):
                    for offset in range(len(methods)):
                        name = methods[(i + offset) % len(methods)]
                        rows[name].append(measure(item, name))
                if args.repeat_orders:
                    warmed["contiguous"] = {
                        name: [measure(item, name) for item in examples]
                        for name in methods
                    }
                    warmed["alternated"] = {name: [] for name in methods}
                    for i, item in enumerate(examples):
                        for offset in range(len(methods)):
                            name = methods[(i + offset) % len(methods)]
                            warmed["alternated"][name].append(measure(item, name))
                # Time the Bridge entity steps separately. Cuckoo counters are
                # touched only after the main replay, never between methods.
                lookup_rows = [entity_lookup_only(item) for item in examples]
                stored_scopes = {scope: len(data["nodes"]) for scope, data in structures.scopes.items()}
                counts = {"entities": len(structures.names), "scopes": stored_scopes}
            finally:
                recovery.close()
        summary = {"dataset": dataset, "samples": len(examples), **counts, "methods": {}}
        for name, method_rows in rows.items():
            summary["methods"][name] = {
                **{stage: timing([row[stage] for row in method_rows]) for stage in ("encode", "search", "prompt", "total", "ann")},
                "historical_serial": times.get((dataset, name)) if name != "recovery" else None,
                "prompt_matches_answer_run": sum(row["prompt_matches_answer_run"] for row in method_rows),
                "fallbacks": sum(bool(row["fallback"]) for row in method_rows),
                "ann_calls": sum(row["ann_calls"] for row in method_rows),
                "mean_visited_entities": statistics.mean(
                    row["visited_entities"] or 0 for row in method_rows
                ) if name in ("tree", "graph") else None,
            }
        summary["bridge_entity_lookup_only"] = {
            stage: timing([row[stage] for row in lookup_rows]) for stage in ("recognize", "cuckoo")
        }
        summary["bridge_entity_lookup_only"]["mean_entities"] = statistics.mean(row["entity_count"] for row in lookup_rows)
        if warmed:
            summary["warm_order_check"] = {
                order: {name: {
                    **{stage: timing([row[stage] for row in method_rows]) for stage in ("encode", "search", "prompt", "total", "ann")},
                    "prompt_matches_answer_run": sum(row["prompt_matches_answer_run"] for row in method_rows),
                } for name, method_rows in order_rows.items()}
                for order, order_rows in warmed.items()
            }
        report["datasets"].append(summary)
        save(OUTPUT / f"{dataset}_{args.samples}_timing_rows{suffix}.json",
             {"methods": rows, "warm_order_check": warmed, "bridge_entity_lookup_only": lookup_rows})
        save(OUTPUT / f"replay_{args.samples}{suffix}.json", report)
        print(json.dumps({"dataset": dataset, "means_ms": {k: round(v["total"]["mean"] * 1000, 3) for k, v in summary["methods"].items()}}), flush=True)
        del corpus, builders, recovery, structures
        import gc
        gc.collect()
    if any(sha(path) != digest for path, digest in old_files.items()):
        raise RuntimeError("Historical artifact changed during read-only audit")
    report.update(passed=True, preserved_historical_files=len(old_files))
    save(OUTPUT / f"replay_{args.samples}{suffix}.json", report)


if __name__ == "__main__":
    main()
