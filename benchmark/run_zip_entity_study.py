"""Compare the ZIP entity paths on fixed cohorts with independent timing."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
RUN = ROOT / "work/zip_entity_study"
STUDY = ROOT / "work/same_api_100"
sys.path[:0] = [str(ROOT), str(STUDY / "deps")]
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

from benchmark.same_api_common import Corpus, PromptBuilder, SharedAPI, aalcr_source_files, get_model, read_json, write_json
from benchmark.run_shared_token_experiment import protection, sha
from benchmark.zip_entity_retrievers import (
    ZipEntityScope, build_ruler, graph_neighbors_for_files, load_graph_relation_groups, load_relations, recognize,
)

METHODS = ("tree_bfs", "graph_entity")
DATASETS = ("aalcr", "medqa")
QUALITY = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore")
VERSION = "zip-entity-1-and-9-v1"


def cohort(dataset, smoke):
    examples = read_json(STUDY / f"full_{dataset}_100_manifest.json")
    assert len(examples) == 100
    return [examples[i] for i in (0, 19, 49, 79, 99)] if smoke else examples


def question(item):
    return item.get("prompt", item.get("question"))


def scope_of(item, dataset):
    return f"{item['document_category']}/{item['document_set_id']}" if dataset == "aalcr" else ""


def digest_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def protected_files():
    files = protection()
    for directory in ("bridge-exact-recovery", "bridge-timing-audit", "bridge-results-summary"):
        files.update({str(p): sha(p) for p in (PROJECT / "outputs" / directory).rglob("*") if p.is_file()})
    for pattern in (
        "benchmark/results/same_api_100/*",
        "work/same_api_100/indexes/*/relations-v2/*",
    ):
        files.update({str(p): sha(p) for p in ROOT.glob(pattern) if p.is_file()})
    return files


def identity():
    sources = (
        "benchmark/run_zip_entity_study.py", "benchmark/zip_entity_retrievers.py",
        "benchmark/same_api_common.py", "benchmark/evaluate_all_methods.py",
        "rag_base/rag_complete.py", "ann/ann_calc.py", "trag_tree/tree.py",
        "trag_tree/node.py", "grag_graph/node.py",
    )
    inputs = [
        STUDY / f"full_{dataset}_100_manifest.json" for dataset in DATASETS
    ] + [
        STUDY / "indexes" / dataset / "relations-v2/relations.sqlite" for dataset in DATASETS
    ]
    archive_value = os.getenv("BRIDGE_REFERENCE_ZIP")
    archive = Path(archive_value).expanduser() if archive_value else None
    return {
        "version": VERSION, "sources": {name: sha(ROOT / name) for name in sources},
        "inputs": {str(path.relative_to(ROOT)): sha(path) for path in inputs},
        "reference_zip_sha256": sha(archive) if archive else None,
    }


def assert_ruler_parity():
    names = ["abc", "heart failure", "heart", "renal failure", "IL-6", '"acute kidney injury"', "failure", "mg"]
    samples = ["abc heart failure and renal failure", "il-6 was noted", "acute kidney injury with 3 mg", "no match"]
    original = build_ruler(names, reference=True)
    equivalent = build_ruler(names)
    for query in samples:
        assert recognize(original, query) == recognize(equivalent, query)


def prepare(dataset, examples, *, smoke):
    import gc
    from rag_base.rag_complete import rank_contexts

    get_model()
    builder = PromptBuilder()
    corpus = Corpus(dataset)
    corpus.warm_dense()
    if dataset == "aalcr":
        all_relations, neighbors_by_file = load_graph_relation_groups(corpus)
    else:
        all_relations, neighbors_by_file = load_relations(corpus), {}
    scopes = {}
    for i, item in enumerate(examples):
        scopes.setdefault(scope_of(item, dataset), []).append((i, item))
    rows = []
    scope_reports = {}
    processed = 0
    for scope, items in scopes.items():
        if scope not in all_relations:
            raise RuntimeError(f"Missing source relations for scope {scope!r}")
        engine = ZipEntityScope(all_relations[scope])
        scope_reports[scope] = engine.describe()
        if not engine.forest:
            raise RuntimeError(f"The ZIP rules constructed no Tree roots for {scope!r}")
        assert engine.graph.nn_model._fit_method == "brute"
        graph_scope_by_question = {}
        if dataset == "aalcr":
            neighbors_by_file_set = {}
            for i, item in items:
                files = aalcr_source_files(item)
                if files is not None:
                    if files not in neighbors_by_file_set:
                        neighbors_by_file_set[files] = graph_neighbors_for_files(neighbors_by_file, files)
                    graph_scope_by_question[i] = (files, neighbors_by_file_set[files])

        def measure(i, item, method):
            q = question(item)
            files, graph_neighbors = graph_scope_by_question.get(i, (None, None)) if method == "graph_entity" else (None, None)
            started = time.perf_counter()
            vector = get_model().encode([q], normalize_embeddings=True)[0]
            encoded = time.perf_counter()
            evidence = corpus.raw_evidence(corpus.dense_ids(vector, scope, source_files=files))
            dense = time.perf_counter()
            contexts, stats = engine.contexts(q, method, rank_contexts, allowed_graph_neighbors=graph_neighbors)
            evidence.sections["Logical Relations and Abstracts"].extend(contexts)
            found = time.perf_counter()
            prompt, tokens = builder.build(q, evidence)
            finished = time.perf_counter()
            if not evidence.sources or any(source["subfolder_path"] != scope for source in evidence.sources if scope):
                raise RuntimeError("Invalid source scope")
            return {
                "dataset": dataset, "method": method, "question_index": i, "question": q,
                "expected_answer": item.get("answer", item.get("expected_answer")),
                "task_id": f"{dataset}:{method}:{i}", "prompt": prompt,
                "prompt_sha256": digest_text(prompt), "context_tokens": tokens,
                "retrieved_sources": evidence.sources, "retrieval_time": finished - started,
                "encode_s": encoded - started, "dense_s": dense - encoded,
                "entity_stage_s": found - dense, "prompt_s": finished - found,
                "retrieval_diagnostics": stats,
            }

        for method in METHODS:
            i, item = items[0]
            measure(i, item, method)
        for i, item in items:
            order = METHODS if i % 2 == 0 else METHODS[::-1]
            for method in order:
                rows.append(measure(i, item, method))
            processed += 1
            if processed % 5 == 0 or processed == len(examples):
                print(json.dumps({"stage": "retrieve", "dataset": dataset, "queries": processed, "total": len(examples)}), flush=True)
        if smoke:
            for method in METHODS:
                i, item = items[0]
                check = measure(i, item, method)
                saved = next(row for row in rows if row["task_id"] == check["task_id"])
                assert check["prompt_sha256"] == saved["prompt_sha256"]
                assert check["retrieved_sources"] == saved["retrieved_sources"]
        del engine
        gc.collect()
    for method in METHODS:
        subset = [row for row in rows if row["method"] == method]
        if not any(row["retrieval_diagnostics"]["lookup_calls"] for row in subset):
            raise RuntimeError(f"No entity lookups for {dataset}/{method}")
        if not any(row["retrieval_diagnostics"]["matched_nodes"] for row in subset):
            raise RuntimeError(f"No matched entity nodes for {dataset}/{method}")
    order = {method: i for i, method in enumerate(METHODS)}
    rows.sort(key=lambda row: (row["question_index"], (order[row["method"]] + row["question_index"]) % len(METHODS)))
    return rows, scope_reports


def generate(api, prepared, directory, workers):
    path = directory / "answer_checkpoint.json"
    pairs = {row["task_id"]: row["prompt_sha256"] for row in prepared}
    answers = read_json(path) if path.exists() else {}
    for key, row in answers.items():
        assert key in pairs and row["prompt_sha256"] == pairs[key] and row["model"] == api.model

    def answer(row):
        started = time.perf_counter()
        response = api.answer(row["prompt"])
        if response["response_model"] != api.model:
            raise RuntimeError("The API returned a different model name")
        return {
            "answer": response["text"], "model": api.model, "response_model": response["response_model"],
            "prompt_sha256": row["prompt_sha256"], "usage": response["usage"],
            "generation_time": time.perf_counter() - started, "max_tokens": response["max_tokens"],
            "finish_reason": response["finish_reason"],
        }

    for _ in range(3):
        pending = [row for row in prepared if row["task_id"] not in answers]
        if not pending:
            break
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(answer, row): row["task_id"] for row in pending}
            for completed in as_completed(futures):
                try:
                    answers[futures[completed]] = completed.result()
                except Exception as error:
                    print(json.dumps({"task": futures[completed], "error_type": type(error).__name__,
                                      "status": getattr(error, "status_code", None)}), flush=True)
                    continue
                write_json(path, answers)
                if len(answers) % 5 == 0 or len(answers) == len(prepared):
                    print(json.dumps({"stage": "answer", "completed": len(answers), "total": len(prepared)}), flush=True)
    if len(answers) != len(prepared):
        raise RuntimeError(f"Incomplete answer checkpoint: {len(answers)}/{len(prepared)}")
    return answers


def evaluate(prepared, answers, directory, *, smoke):
    import numpy as np
    from benchmark.evaluate_all_methods import evaluate_single_file

    results = []
    for dataset in DATASETS:
        for method in METHODS:
            rows = []
            selected = sorted((row for row in prepared if row["dataset"] == dataset and row["method"] == method),
                              key=lambda row: row["question_index"])
            assert len(selected) == (5 if smoke else 100)
            for source in selected:
                row = {key: value for key, value in source.items() if key != "prompt"}
                assert answers[row["task_id"]]["prompt_sha256"] == row["prompt_sha256"]
                row.update(answers[row["task_id"]])
                row["time"] = row["retrieval_time"] + row["generation_time"]
                pieces = sum(row[key] for key in ("encode_s", "dense_s", "entity_stage_s", "prompt_s"))
                assert abs(row["retrieval_time"] - pieces) < 1e-7
                rows.append(row)
            path = directory / f"{dataset}_{method}_predictions.json"
            write_json(path, rows)
            metrics = evaluate_single_file(str(path), f"{dataset} {method}", skip_bertscore=smoke)
            assert metrics["samples"] == len(rows) and all(math.isfinite(metrics[key]) for key in QUALITY if not (smoke and key == "BERTScore"))
            times = [row["retrieval_time"] for row in rows]
            stats = [row["retrieval_diagnostics"] for row in rows]
            results.append({
                "dataset": dataset, "method": method, "samples": len(rows), "metrics": metrics,
                "retrieval": {"mean": statistics.mean(times), "p50": float(np.percentile(times, 50)),
                              "p95": float(np.percentile(times, 95))},
                "stage_mean_seconds": {
                    **{key: statistics.mean(row[key] for row in rows) for key in ("encode_s", "dense_s", "entity_stage_s", "prompt_s")},
                    **{key: statistics.mean(row[key] for row in stats) for key in ("ner_s", "lookup_s", "context_rank_s")},
                },
                "query_work": {
                    **{f"mean_{key}": statistics.mean(row[key] for row in stats) for key in ("ner_calls", "lookup_calls", "matched_nodes", "ranked_contexts")},
                    "queries_with_entity_hits": sum(row["matched_nodes"] > 0 for row in stats),
                },
                "prediction_file": str(path),
            })
            write_json(directory / "evaluation_progress.json", results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("smoke", "full"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    from dotenv import load_dotenv
    import faiss
    import torch
    from threadpoolctl import threadpool_limits

    load_dotenv(ROOT / ".env")
    api = SharedAPI()
    if api.model != "deepseek-v4.1-flash":
        raise RuntimeError("Expected the same DeepSeek model as the prior comparison")
    smoke = args.stage == "smoke"
    RUN.mkdir(exist_ok=True, parents=True)
    lock = (RUN / "study.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    directory = RUN / args.stage
    directory.mkdir(exist_ok=True)
    current = identity()
    if not smoke:
        gate = read_json(RUN / "smoke/report.json")
        assert gate["passed"] and gate["identity"] == current and gate["model"] == api.model
    manifest = directory / "identity.json"
    saved = {**current, "stage": args.stage, "model": api.model, "endpoint": api.base}
    if manifest.exists() and read_json(manifest) != saved:
        raise RuntimeError("Run identity changed; do not reuse earlier checkpoints")
    write_json(manifest, saved)
    protected = protected_files()
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    prepared, indexes = [], {}
    with threadpool_limits(limits=1):
        assert_ruler_parity()
        for dataset in DATASETS:
            output = directory / f"{dataset}_prepared.json"
            if output.exists():
                checkpoint = read_json(output)
                rows, report = checkpoint["rows"], checkpoint["index"]
            else:
                rows, report = prepare(dataset, cohort(dataset, smoke), smoke=smoke)
                write_json(output, {"rows": rows, "index": report})
            prepared.extend(rows)
            indexes[dataset] = report
    answers = generate(api, prepared, directory, args.workers)
    with threadpool_limits(limits=1):
        results = evaluate(prepared, answers, directory, smoke=smoke)
    assert all(sha(path) == value for path, value in protected.items())
    assert identity() == current
    write_json(directory / "report.json", {
        "passed": True, "stage": args.stage, "identity": current, "model": api.model,
        "samples_per_cell": 5 if smoke else 100, "successful_answers": len(answers),
        "results": results, "index": indexes, "protected_files_verified": len(protected),
    })
    print(json.dumps({"passed": True, "stage": args.stage, "total": len(answers)}), flush=True)


if __name__ == "__main__":
    main()
