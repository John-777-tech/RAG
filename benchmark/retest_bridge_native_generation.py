"""Replay the fixed generation panels and call DeepSeek only for new Bridge prompts."""

import argparse
import fcntl
import math
from pathlib import Path
import random
import statistics
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.run_generation_benchmarks import (
    DATASETS, QUALITY, RUN, TEST_COUNT, GenerationCorpus, GenerationPrompt,
    api_for, configure, read_json, write_json,
)
from benchmark.audit_generation_quality import BASELINES, OUTPUT, audit
from benchmark.generation_benchmark_data import digest
from benchmark.same_api_common import sha
from rag_base.bridge_native_generation import BRIDGE_CANDIDATES, VERSION, BridgeDemonstrations


METHOD = "bridge_native"
PROMPT_ONLY = "bridge_native_prompt_only"
SUBSET = frozenset(random.Random(42).sample(range(TEST_COUNT), 12))
OLD = "bridge_adaptive"


def output_dir(dataset):
    return OUTPUT / VERSION / dataset


def protected_files():
    paper = OUTPUT.parent / "bridge-latest-main-table"
    paths = [paper / "Bridge-RAG_Main_Results_Four_Benchmarks.pdf", paper / "AESLC_DART_Benchmark_Report.json"]
    for dataset in DATASETS:
        directory = RUN / dataset
        paths.extend(directory / name for name in ("test_panel.json", "prepared.json", "report.json", "answer_checkpoint.json"))
        paths.extend(directory.glob("*_predictions.json"))
    return {str(path): digest(path) for path in paths}


def prepare(dataset):
    from rag_base.exact_bridge_recovery import ExactBridgeRecovery

    corpus = GenerationCorpus(dataset)
    directory = output_dir(dataset)
    source = corpus.directory
    panel = read_json(source / "test_panel.json")
    original = {row["question_index"]: row for row in read_json(source / "prepared.json")["rows"] if row["method"] == OLD}
    assert len(panel) == len(original) == TEST_COUNT
    corpus.load_vectors()
    corpus.warm_dense()
    old_builder = GenerationPrompt(dataset)
    reranker = BridgeDemonstrations(dataset, corpus, read_json(source / "train_examples.json"), old_builder.encoding)
    engine = ExactBridgeRecovery(ROOT, dataset, corpus.v4_work, batch_size=2, entities_file=corpus.entities_file)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")

    def measure(i, optimized):
        item = panel[i]
        query = item["input"]
        start = time.perf_counter()
        vector = engine.encode_query(query)
        encoded = time.perf_counter()
        evidence = engine.retrieve(query, vector, "", k=BRIDGE_CANDIDATES if optimized else 3,
                                   include_abstracts=not optimized)
        if optimized:
            ranked, selection = reranker.choose(item, vector, evidence)
        searched = time.perf_counter()
        if optimized:
            prompt, selected, count, examples = reranker.prompt(item, ranked)
        else:
            prompt, count = old_builder.build(query, evidence)
        finished = time.perf_counter()
        timing = {"retrieval_time": finished - start, "zip_stage_s": searched - encoded,
                  "encode_s": encoded - start, "prompt_s": finished - searched}
        if not optimized:
            assert sha(prompt) == original[i]["prompt_sha256"], f"Historical prompt mismatch: {dataset}/{i}"
            return timing
        assert selected and set(selected) <= set(ranked)
        return original[i] | timing | {
            "method": METHOD, "task_id": f"{dataset}:{METHOD}:{i}", "prompt": prompt, "prompt_sha256": sha(prompt),
            "context_tokens": count, "example_text": examples, "pre_stage_s": 0.0, "relation_text_chars": 0,
            "retrieved_sources": [{"chunk_id": cid, **corpus.metadata[cid]} for cid in selected],
            "retrieval_diagnostics": evidence.diagnostics | selection | {
                "method": VERSION, "example_ids": selected,
                "examples_from_bridge": len(set(selected) & set(selection["bridge_candidates"])),
            },
        }

    try:
        for optimized in (False, True):
            measure(0, optimized)
        rows, previous = [], []
        for i, item in enumerate(panel):
            if i % 2:
                row = measure(i, True)
                before = measure(i, False)
            else:
                before = measure(i, False)
                row = measure(i, True)
            rows.append(row)
            previous.append(before)
            if (i + 1) % 20 == 0:
                print(dataset, "retrieval pairs", i + 1, flush=True)
    finally:
        engine.close()

    controls = []
    for i in sorted(SUBSET):
        saved = original[i]
        ids = [int(s["chunk_id"]) for s in saved["retrieved_sources"]]
        prompt, selected, count, _ = reranker.prompt(panel[i], ids)
        assert ids == selected, f"Prompt-only check unexpectedly changed evidence IDs for question {i}"
        controls.append(saved | {"method": PROMPT_ONLY, "task_id": f"{dataset}:{PROMPT_ONLY}:{i}",
                                 "prompt": prompt, "prompt_sha256": sha(prompt), "context_tokens": count})
    write_json(directory / "prepared.json", {
        "version": VERSION, "rows": rows, "prompt_only_control": controls, "previous_replay": previous,
        "protected": protected_files(), "corpus": corpus.identity,
        "implementation": {str(file.relative_to(ROOT)): digest(file) for file in (
            Path(__file__), ROOT / "rag_base/bridge_native_generation.py",
            ROOT / "rag_base/bridge_retrieval.py", ROOT / "rag_base/exact_bridge_recovery.py")},
    })


def latency(rows, key):
    from numpy import percentile

    values = [row[key] for row in rows]
    return {"mean": statistics.mean(values), "p95": float(percentile(values, 95))}


def evaluate(dataset, workers):
    from benchmark.evaluate_all_methods import evaluate_single_file, extract_answer_from_text
    from benchmark.run_zip_entity_study import generate
    from rouge_score.rouge_scorer import RougeScorer

    directory = output_dir(dataset)
    corpus = GenerationCorpus(dataset)
    prepared_path = directory / "prepared.json"
    prepared = read_json(prepared_path)
    assert prepared["protected"] == protected_files()
    assert all(digest(ROOT / path) == checksum for path, checksum in prepared["implementation"].items())
    api = api_for(corpus)
    identity = {"prepared_sha256": digest(prepared_path), "model": api.model}
    identity_path = directory / "identity.json"
    if identity_path.exists() and read_json(identity_path) != identity:
        raise RuntimeError("Prepared prompts changed after the API run started")
    write_json(identity_path, identity)
    rows = prepared["rows"]
    controls = prepared["prompt_only_control"]
    if not (directory / "answer_checkpoint.json").exists():
        generate(api, rows[:3], directory, workers=3)
    answers = generate(api, rows + controls, directory, workers=workers)
    predictions = []
    for row in rows:
        answer = answers[row["task_id"]]
        assert sha(row["prompt"]) == row["prompt_sha256"] == answer["prompt_sha256"]
        assert abs(row["retrieval_time"] - sum(row[k] for k in ("encode_s", "zip_stage_s", "prompt_s"))) < 1e-8
        predictions.append({key: value for key, value in row.items() if key not in ("prompt", "example_text")} |
                           answer | {"time": row["retrieval_time"] + answer["generation_time"]})
    path = directory / "predictions.json"
    write_json(path, predictions)
    metrics = evaluate_single_file(str(path), f"{dataset} Bridge RAG native generation")
    assert metrics["samples"] == TEST_COUNT and all(math.isfinite(metrics[name]) for name in QUALITY)
    old = read_json(corpus.directory / "answer_checkpoint.json")
    rouge = RougeScorer(["rouge1"], use_stemmer=True)
    control = []
    for row in controls:
        i = row["question_index"]
        matched = [old[f"{dataset}:{OLD}:{i}"], answers[row["task_id"]], answers[rows[i]["task_id"]]]
        control.append({"index": i, **{
            key: rouge.score(row["expected_answer"], extract_answer_from_text(value["answer"]))["rouge1"].fmeasure
            for key, value in zip(("previous", "prompt_only", "full_fix"), matched, strict=True)
        }})
    initial_results = read_json(corpus.directory / "report.json")["results"]
    baseline = next(row for row in initial_results if row["method"] == BASELINES[dataset])
    previous = next(row for row in initial_results if row["method"] == OLD)
    current_audit = audit(dataset, optimized=directory)
    assert prepared["protected"] == protected_files()
    report = {
        "dataset": dataset, "version": VERSION, "model": api.model, "samples": TEST_COUNT,
        "metrics": {key: metrics[key] for key in QUALITY}, "previous_metrics": previous["metrics"],
        "baseline": BASELINES[dataset], "baseline_metrics": baseline["metrics"],
        "complete_retrieval": latency(rows, "retrieval_time"), "zip_stage": latency(rows, "zip_stage_s"),
        "previous_replay_complete_retrieval": latency(prepared["previous_replay"], "retrieval_time"),
        "previous_replay_zip_stage": latency(prepared["previous_replay"], "zip_stage_s"),
        "bridge_example_questions": sum(row["retrieval_diagnostics"]["examples_from_bridge"] > 0 for row in rows),
        "bridge_exclusive_example_questions": sum(bool(set(row["retrieval_diagnostics"]["example_ids"]) &
            (set(row["retrieval_diagnostics"]["bridge_candidates"]) - set(row["retrieval_diagnostics"]["dense_candidates"]))) for row in rows),
        "prompt_only_subset_means": {k: statistics.mean(row[k] for row in control) for k in ("previous", "prompt_only", "full_fix")},
        "prompt_only_subset": control, "paired_against_baseline": current_audit, "protected_files_verified": len(prepared["protected"]),
    }
    write_json(directory / "report.json", report)
    print(dataset, "complete", report["metrics"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    import torch

    configure()
    torch.set_num_threads(1)
    directory = output_dir(args.dataset)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "prepare":
            prepare(args.dataset)
        else:
            evaluate(args.dataset, args.workers)


if __name__ == "__main__":
    main()
