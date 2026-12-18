"""Isolated, paired 100-Q study with common API and complete retrieval timing."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "work/same_api_100"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RUN / "deps"))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(MPLCONFIGDIR=str(RUN / "matplotlib"), NUMBA_CACHE_DIR=str(RUN / "numba_cache"),
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("BRIDGE_API_RPM", "480")

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
from benchmark.same_api_common import (VERSION, PROTOCOL_REVISION, Corpus, DenseRetriever, SharedAPI, BridgeAdapter, PromptBuilder,
                                       get_model, measured_query, read_json, write_json)
from benchmark.same_api_graph import build_relations, EntityStructures, StructuredRetriever
from benchmark.same_api_raptor import build_raptor, RaptorRetriever

METHODS = ["naive", "raptor", "tree", "graph", "bridge"]
RESULTS = ROOT / "benchmark/results/same_api_100"


def protect_previous():
    old = ROOT.parents[1] / "CFT-RAG-2025/benchmark/results"
    files = list(old.rglob("*.json"))
    files += [p for p in (ROOT.parents[2] / "outputs/bridge-rag-v4").iterdir() if p.is_file()]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    target = RUN / "protected_previous_hashes.json"
    if target.exists() and read_json(target) != hashes:
        raise RuntimeError("Historical results or v4 release changed")
    write_json(target, hashes)
    return hashes


def fixed_examples(name, count, seed):
    rows = read_json(ROOT / f"work/v4_run/full_{name}_sample_manifest.json")
    if not 1 <= count <= min(100, len(rows)):
        raise ValueError("Samples per dataset must be between 1 and 100")
    if count < len(rows):
        rows = [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), count))]
    return rows


def samples(name, *, smoke, corpus, seed, count=100):
    rows = fixed_examples(name, count, seed)
    if smoke:
        if name == "aalcr":
            rows = [r for r in rows if len(corpus.scopes.get(f"{r['document_category']}/{r['document_set_id']}", []))]
        rows = rows[:2]
    if len(rows) != (min(2, count) if smoke else count):
        raise RuntimeError("Invalid paired question cohort")
    write_json(RUN / f"{'smoke' if smoke else 'full'}_{name}_{count}_manifest.json", rows)
    return rows


def latency_summary(rows):
    import numpy as np
    fields = ["query_embedding_time", "index_search_time", "context_assembly_time", "retrieval_time", "generation_time", "time"]
    result = {}
    for field in fields:
        values = [r[field] for r in rows]
        result[field] = {"mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}
    return result


def run_method(corpus, examples, retriever, api, builder, *, smoke, workers):
    from benchmark.evaluate_all_methods import evaluate_single_file
    name = retriever.method
    path = RESULTS / f"{corpus.name}_{name}_{'smoke2' if smoke else str(len(examples))}_{VERSION}.json"
    identity = {"corpus": corpus.identity, "method": name, "model": api.model, "endpoint": api.base,
                "protocol_revision": PROTOCOL_REVISION,
                "workers": workers, "context_tokens": builder.max_context_tokens,
                "questions": [r.get("prompt", r.get("question")) for r in examples]}
    if name == "bridge":
        from rag_base.bridge_enhancements import BRIDGE_QUERY_VERSION
        identity["bridge_query_version"] = BRIDGE_QUERY_VERSION
        path = path.with_name(path.stem + "_" + BRIDGE_QUERY_VERSION + path.suffix)
    sidecar = path.with_name(path.stem + "_identity.json")
    if sidecar.exists() and read_json(sidecar) != identity:
        raise RuntimeError("Checkpoint protocol/cohort mismatch")
    if path.exists() and not sidecar.exists() and not smoke:
        raise RuntimeError("Unverified formal checkpoint")
    write_json(sidecar, identity)
    completed = {r["question"]: r for r in read_json(path) if not r.get("error")} if path.exists() else {}
    evaluation_path = path.with_name(path.stem + "_evaluation.json")
    if len(completed) == len(examples) and evaluation_path.is_file():
        saved = read_json(evaluation_path)
        if saved.get("samples") == len(examples) and saved.get("serial_retrieval_replay"):
            print(f"Reusing verified {corpus.name}/{name}: {len(completed)} answers and timings", flush=True)
            return saved
    # Every method receives the same model warmup and one untimed retrieval warmup.
    first = examples[0]; question = first.get("prompt", first.get("question"))
    scope = f"{first['document_category']}/{first['document_set_id']}" if corpus.name == "aalcr" else ""
    vector = get_model().encode([question], normalize_embeddings=True)[0]
    retriever.retrieve(question, vector, scope)
    for attempt in range(3):
        pending = [r for r in examples if r.get("prompt", r.get("question")) not in completed]
        if not pending:
            break
        print(f"API evaluation {corpus.name}/{name}: {len(completed)}/{len(examples)} successful, {len(pending)} pending", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(measured_query, item, corpus, retriever, api, builder): item for item in pending}
            for future in as_completed(futures):
                item = futures[future]; q = item.get("prompt", item.get("question"))
                try:
                    row = future.result()
                    if abs(row["time"] - row["retrieval_time"] - row["generation_time"]) > 1e-6:
                        raise RuntimeError("Timing components do not sum to end-to-end latency")
                    completed[q] = row
                except Exception as exc:
                    print(f"Query pending retry: dataset={corpus.name}, method={name}, error_type={type(exc).__name__}", flush=True)
                ordered = [completed[r.get("prompt", r.get("question"))] for r in examples if r.get("prompt", r.get("question")) in completed]
                write_json(path, ordered)
                print(f"API progress {corpus.name}/{name}: {len(completed)}/{len(examples)}", flush=True)
    if len(completed) != len(examples):
        raise RuntimeError(f"Incomplete formal results: {corpus.name}/{name}")
    rows = [completed[r.get("prompt", r.get("question"))] for r in examples]
    metrics = evaluate_single_file(str(path), f"{name} (same API)", skip_bertscore=False)
    if metrics is None:
        raise RuntimeError("Evaluation unavailable")
    timings = latency_summary(rows)
    # Isolated retrieval-only serial replay measures warm retrieval without API
    # or concurrent network-worker CPU contention. No answer API call is made.
    serial = []
    for item in examples:
        q = item.get("prompt", item.get("question")); scope = f"{item['document_category']}/{item['document_set_id']}" if corpus.name == "aalcr" else ""
        start = time.perf_counter()
        vec = get_model().encode([q], normalize_embeddings=True)[0]
        ev = retriever.retrieve(q, vec, scope); builder.build(q, ev)
        serial.append(time.perf_counter() - start)
    import numpy as np
    result = {"dataset": corpus.name, "method": name, "samples": len(rows), "prediction_file": str(path.relative_to(ROOT)),
              "metrics": metrics, "live_timing": timings, "serial_retrieval_replay": {"mean": float(np.mean(serial)),
              "p50": float(np.percentile(serial, 50)), "p95": float(np.percentile(serial, 95))},
              "mean_context_tokens": float(np.mean([r["context_tokens"] for r in rows]))}
    write_json(path.with_name(path.stem + "_evaluation.json"), result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "full"], required=True)
    parser.add_argument("--datasets", nargs="+", choices=["aalcr", "medqa"], default=["aalcr", "medqa"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--index-workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args();os.chdir(ROOT)
    RUN.mkdir(parents=True, exist_ok=True);RESULTS.mkdir(parents=True, exist_ok=True)
    previous = protect_previous()
    cfg = read_json(ROOT / "work/v4_run/full_report.json")["bridge_config"]
    for key, value in cfg.items():
        name = "BRIDGE_MAX_DEPTH" if key == "max_hierarchy_depth" else "BRIDGE_" + key.upper()
        os.environ[name] = str(int(value)) if isinstance(value, bool) else str(value)
    os.environ["BRIDGE_STRICT_PROVENANCE"] = "1"
    smoke = args.stage == "smoke"
    api, builder = SharedAPI(), PromptBuilder()
    if not smoke:
        gate = read_json(RUN / "smoke_report.json")["metadata"]
        if not gate["passed"] or gate["model"] != api.model or not set(args.methods).issubset(gate["methods"]) or gate["datasets"] != args.datasets or gate.get("protocol_revision") != PROTOCOL_REVISION:
            raise RuntimeError("Matching all-method smoke test required")
    from urllib.parse import urlsplit
    from importlib.metadata import version
    metadata = {"version": VERSION, "protocol_revision": PROTOCOL_REVISION, "passed": False, "stage": args.stage, "pid": os.getpid(),
                "started_at": datetime.now(timezone.utc).isoformat(), "model": api.model, "endpoint_host": urlsplit(api.base).hostname,
                "methods": args.methods, "datasets": args.datasets, "samples_per_dataset": args.samples, "seed": args.seed, "query_workers": args.workers,
                "index_workers": args.index_workers, "summary_api_rpm": int(os.environ["BRIDGE_API_RPM"]),
                "generation": {"temperature": 0, "answer_thinking": "provider_default", "answer_tokens": [8192,16384,32768],
                               "index_thinking": "disabled", "answer_contract": "short-reference-v1"},
                "timing": "perf_counter, query embedding + search + prompt assembly; generation separately; live concurrency fixed; serial retrieval replay reported separately; indexes warmed",
                "context": {"top_k": 3, "max_context_tokens": 8000, "embedding": "all-MiniLM-L6-v2", "torch_query_threads": 1},
                "corpus_scope": "functional partial-source fixtures; not quality estimates" if smoke else "full original corpus; no question-dependent source selection",
                "implementations": {"naive": "exact cosine FAISS", "raptor": "source-file UMAP+soft GMM recursive summaries, all-level search",
                                    "tree": "ANN entity source-relation spanning forest", "graph": "ANN typed source-relation graph, 3-hop incident expansion",
                                    "bridge": "unchanged v4 forest/filter/context index; common answer prompt"},
                "dependencies": {p:version(p) for p in ['numpy','scipy','scikit-learn','faiss-cpu','umap-learn','numba']}}
    report_path = RUN / (f"{args.stage}_report.json" if args.samples == 100 else f"{args.stage}_{args.samples}_report.json")
    report = {"metadata": metadata, "results": []}
    if report_path.exists():
        old = read_json(report_path)
        if old.get("metadata", {}).get("model") == api.model:
            report["results"] = old.get("results", [])
    write_json(report_path, report)
    import torch,faiss
    from threadpoolctl import threadpool_limits
    for dataset in args.datasets:
        torch.set_num_threads(4)
        initial = fixed_examples(dataset, args.samples, args.seed)[:2]
        smoke_scopes = [f"{r['document_category']}/{r['document_set_id']}" for r in initial] if dataset == "aalcr" else None
        corpus = Corpus(dataset, smoke=smoke, smoke_scopes=smoke_scopes);examples = samples(dataset, smoke=smoke, corpus=corpus, seed=args.seed, count=args.samples)
        corpus.warm_dense();faiss.omp_set_num_threads(1)
        raptor_directory, structures = None, None
        for method in args.methods:
            if method == "raptor" and raptor_directory is None:
                torch.set_num_threads(4)
                raptor_directory = build_raptor(corpus, api, args.index_workers)
            if method in ("tree", "graph") and structures is None:
                torch.set_num_threads(4)
                structures = EntityStructures(corpus, build_relations(corpus, api, args.index_workers))
            torch.set_num_threads(1)
            with threadpool_limits(limits=1):
                if method == "naive": retriever = DenseRetriever(corpus)
                elif method == "raptor": retriever = RaptorRetriever(corpus, raptor_directory)
                elif method in ("tree", "graph"): retriever = StructuredRetriever(structures, method)
                else: retriever = BridgeAdapter(corpus)
                result = run_method(corpus, examples, retriever, api, builder, smoke=smoke, workers=args.workers)
                report["results"] = [r for r in report["results"] if (r["dataset"],r["method"])!=(dataset,method)] + [result]
                write_json(report_path, report)
                if hasattr(retriever,"close"): retriever.close()
                del retriever;gc.collect()
        del structures,corpus;gc.collect()
    for name, digest in previous.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError("Protected historical result changed")
    metadata["passed"] = True;metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    metadata["protected_files_verified"] = len(previous)
    write_json(report_path, report)
    print(json.dumps({"passed":True,"results":len(report['results']),"report":str(report_path)},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
