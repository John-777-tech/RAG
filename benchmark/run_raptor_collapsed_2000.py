"""Run the same-API RAPTOR budget variant without rebuilding prior indexes."""
import argparse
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
RUN = ROOT / "work/raptor_collapsed_2000"
STUDY = ROOT / "work/same_api_100"
sys.path[:0] = [str(ROOT), str(STUDY / "deps")]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

from benchmark.raptor_collapsed_budget import BUDGET, VERSION, CollapsedBudgetRaptor, prefix_within_budget
from benchmark.run_shared_token_experiment import protection, sha
from benchmark.run_zip_entity_study import generate, scope_of
from benchmark.same_api_common import Corpus, PromptBuilder, SharedAPI, get_model, read_json, write_json

DATASETS = ("aalcr", "medqa")
QUALITY = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore")


def code_and_data():
    files = [
        ROOT / "benchmark" / name for name in (
            "run_raptor_collapsed_2000.py", "raptor_collapsed_budget.py", "same_api_raptor.py",
            "same_api_common.py", "run_zip_entity_study.py", "evaluate_all_methods.py",
        )
    ]
    for name in DATASETS:
        files += [
            STUDY / f"full_{name}_100_manifest.json",
            STUDY / "indexes" / name / "raptor/manifest.json",
        ]
    return {str(path.relative_to(ROOT)): sha(path) for path in files}


def validate_stopping(encoding):
    long = " repeated" * (BUDGET + 1)
    # First overflow terminates ranked accumulation even when a later node fits.
    ranked = [(0, 0.9, "first"), (1, 0.8, long), (2, 0.7, "later")]
    chosen, text, count, stopper = prefix_within_budget(ranked, encoding)
    assert chosen == [(0, 0.9)] and text == "first" and count == 1 and stopper == 0.8
    chosen, text, count, stopper = prefix_within_budget(ranked[1:], encoding)
    assert not chosen and not text and count == 0 and stopper == 0.8


def prepare(dataset, samples, *, verify_full_rank):
    import gc

    corpus = Corpus(dataset)
    builder = PromptBuilder()
    engine = CollapsedBudgetRaptor(corpus, corpus.directory / "raptor", builder.encoding)
    validate_stopping(builder.encoding)
    model = get_model()

    def query(item, i):
        text = item.get("prompt", item.get("question"))
        scope = scope_of(item, dataset)
        start = time.perf_counter()
        vector = model.encode([text], normalize_embeddings=True)[0]
        encoded = time.perf_counter()
        evidence = engine.retrieve(text, vector, scope)
        searched = time.perf_counter()
        prompt, context_tokens = builder.build(text, evidence)
        finished = time.perf_counter()
        assert context_tokens == evidence.diagnostics["retrieved_tokens"] <= BUDGET
        assert len(evidence.sources) == len(evidence.diagnostics["selected"])
        if verify_full_rank:
            exhaustive = engine.retrieve(text, vector, scope, whole_index=True)
            assert exhaustive.diagnostics == evidence.diagnostics
            assert exhaustive.sections == evidence.sections and exhaustive.sources == evidence.sources
        return {
            "task_id": f"{dataset}:{VERSION}:{i}", "dataset": dataset, "method": VERSION, "question_index": i,
            "question": text, "expected_answer": item.get("answer", item.get("expected_answer")),
            "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "context_tokens": context_tokens, "retrieved_sources": evidence.sources,
            "retrieval_diagnostics": evidence.diagnostics, "retrieval_time": finished - start,
            "query_embedding_time": encoded - start, "index_search_time": searched - encoded,
            "context_assembly_time": finished - searched,
        }

    warm_scopes = set()
    for i, item in samples:
        scope = scope_of(item, dataset)
        if scope not in warm_scopes:
            query(item, i)
            warm_scopes.add(scope)
    prepared = [query(item, i) for i, item in samples]
    for key in ("query_embedding_time", "index_search_time", "context_assembly_time"):
        assert all(row[key] >= 0 for row in prepared)
    del engine, corpus
    gc.collect()
    return prepared


def summarize(prepared, answers, directory, smoke):
    import numpy as np
    from benchmark.evaluate_all_methods import evaluate_single_file

    results = []
    for dataset in DATASETS:
        rows = []
        for raw in prepared:
            if raw["dataset"] != dataset:
                continue
            row = {key: value for key, value in raw.items() if key != "prompt"}
            answer = answers[row["task_id"]]
            assert answer["prompt_sha256"] == row["prompt_sha256"]
            assert hashlib.sha256(raw["prompt"].encode()).hexdigest() == row["prompt_sha256"]
            row.update(answer)
            row["time"] = row["retrieval_time"] + row["generation_time"]
            assert abs(sum(row[k] for k in ("query_embedding_time", "index_search_time", "context_assembly_time"))
                       - row["retrieval_time"]) < 1e-8
            rows.append(row)
        assert len(rows) == (5 if smoke else 100)
        path = directory / f"{dataset}_predictions.json"
        write_json(path, rows)
        metrics = evaluate_single_file(str(path), f"{dataset} RAPTOR collapsed 2000", skip_bertscore=smoke)
        assert metrics["samples"] == len(rows)
        assert all(math.isfinite(metrics[key]) for key in QUALITY if key != "BERTScore" or not smoke)
        times = [row["retrieval_time"] for row in rows]
        nodes = [len(row["retrieved_sources"]) for row in rows]
        results.append({
            "dataset": dataset, "method": "raptor", "samples": len(rows), "metrics": metrics,
            "serial_retrieval_replay": {"mean": statistics.mean(times), "p50": float(np.percentile(times, 50)),
                                       "p95": float(np.percentile(times, 95))},
            "stage_mean_seconds": {key: statistics.mean(row[key] for row in rows)
                                   for key in ("query_embedding_time", "index_search_time", "context_assembly_time")},
            "mean_nodes": statistics.mean(nodes), "max_nodes": max(nodes),
            "queries_over_three_nodes": sum(count > 3 for count in nodes),
            "empty_context_queries": sum(count == 0 for count in nodes),
            "mean_context_tokens": statistics.mean(row["context_tokens"] for row in rows),
            "max_context_tokens": max(row["context_tokens"] for row in rows),
            "prediction_file": str(path),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "full"), required=True)
    args = parser.parse_args()
    from dotenv import load_dotenv
    import faiss
    import torch
    from threadpoolctl import threadpool_limits

    load_dotenv(ROOT / ".env")
    api = SharedAPI()
    assert api.model == "deepseek-v4.1-flash"
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    smoke = args.stage == "smoke"
    directory = RUN / args.stage
    directory.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "study.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = {
        "model": api.model, "endpoint": api.base, "policy": VERSION, "budget": BUDGET,
        "inputs_sha256": code_and_data(),
    }
    if not smoke:
        gate = read_json(RUN / "smoke/report.json")
        assert gate["passed"] and gate["identity"] == identity and gate["successful_answers"] == 10
        assert all(row["max_context_tokens"] <= BUDGET for row in gate["results"])
    path = directory / "identity.json"
    if path.exists() and read_json(path) != identity:
        raise RuntimeError("RAPTOR checkpoint identity mismatch")
    write_json(path, identity)
    old_files = protection()
    for folder in ("bridge-exact-recovery", "bridge-zip-entity-comparison", "bridge-main-table-adaptive"):
        old_files.update({str(path): sha(path) for path in (PROJECT / "outputs" / folder).rglob("*") if path.is_file()})

    prepared = []
    with threadpool_limits(limits=1):
        for dataset in DATASETS:
            examples = read_json(STUDY / f"full_{dataset}_100_manifest.json")
            assert len(examples) == 100
            indices = (0, 19, 49, 79, 99) if smoke else range(100)
            output = directory / f"{dataset}_prepared.json"
            if output.exists():
                rows = read_json(output)
                assert [row["question_index"] for row in rows] == list(indices)
                assert all(row["question"] == examples[row["question_index"]].get(
                    "prompt", examples[row["question_index"]].get("question")) for row in rows)
            else:
                rows = prepare(dataset, [(i, examples[i]) for i in indices], verify_full_rank=smoke)
                write_json(output, rows)
            prepared.extend(rows)
            print(json.dumps({"stage": "retrieval_complete", "dataset": dataset, "samples": len(rows),
                              "over_three_nodes": sum(len(row["retrieved_sources"]) > 3 for row in rows),
                              "empty_context": sum(not row["retrieved_sources"] for row in rows)}), flush=True)
    if smoke:
        assert any(len(row["retrieved_sources"]) > 3 for row in prepared)
    answers = generate(api, prepared, directory, workers=8)
    with threadpool_limits(limits=1):
        results = summarize(prepared, answers, directory, smoke)
    assert all(sha(path) == digest for path, digest in old_files.items())
    assert code_and_data() == identity["inputs_sha256"]
    write_json(directory / "report.json", {
        "passed": True, "stage": args.stage, "identity": identity, "successful_answers": len(answers),
        "protected_files_verified": len(old_files), "results": results,
        "timing": "Warm single-thread serial query encoding, exact all-level retrieval with token accounting, and full Prompt assembly. No loading, offline indexing or API.",
    })
    print(json.dumps({"passed": True, "stage": args.stage, "answers": len(answers)}), flush=True)


if __name__ == "__main__":
    main()
