"""Replay only AALCR Bridge's document-scoped retrieval, then evaluate with DeepSeek."""

import argparse
import fcntl
import math
from pathlib import Path
import statistics
import sys
import time
from urllib.parse import urlsplit
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.audit_aalcr_raptor import (
    HISTORICAL, OUTPUT, PANEL, PROJECT, RAPTOR, bridge_engine, compare, question, scope_of, stats,
)
from benchmark.generation_benchmark_data import digest
from benchmark.run_zip_entity_study import QUALITY, generate
from benchmark.same_api_common import Corpus, SharedAPI, aalcr_source_files, read_json, sha, write_json
from rag_base.bridge_long_document import MAX_CONTEXT_TOKENS, VERSION, LongDocumentBridge


FIRST = OUTPUT / VERSION
DIRECT = "bridge-long-document-v2"
MAIN = PROJECT / "outputs/bridge-latest-main-table"


def protected_results():
    paths = [PANEL, RAPTOR / "aalcr_prepared.json", RAPTOR / "aalcr_predictions.json",
             RAPTOR / "medqa_predictions.json", RAPTOR / "report.json",
             HISTORICAL / "aalcr_bridge_adaptive_predictions.json", HISTORICAL / "aalcr_graph_entity_predictions.json",
             HISTORICAL / "report.json", OUTPUT / "historical_paired.json",
             PROJECT / "outputs/bridge-aalcr-global-evaluation/report.json",
             PROJECT / "outputs/bridge-zip-entity-comparison/comparison_results.json",
             PROJECT / "outputs/same-api-100/same_api_100_results.json",
             PROJECT / "outputs/bridge-generation-quality-audit/AESLC_DART_Bridge_RAG_Quality_Retest.json",
             PROJECT / "outputs/bridge-exact-recovery/full_report.json"]
    paths.extend(MAIN.glob("*.pdf"))
    return {str(path): digest(path) for path in paths}


def prepare(run, direct):
    import tiktoken

    panel = read_json(PANEL)
    assert len(panel) == 100
    scopes = [(scope_of(item, "aalcr"), aalcr_source_files(item)) for item in panel]
    assert all(files for _, files in scopes)
    corpus = Corpus("aalcr")
    engine = bridge_engine()
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    variant = DIRECT if direct else VERSION
    unchanged_evidence = read_json(FIRST / "prepared.json")["rows"] if direct else None
    try:
        reranker = LongDocumentBridge(corpus, engine, tiktoken.get_encoding("cl100k_base"), scopes)

        def measure(i):
            item = panel[i]
            scope, files = scopes[i]
            query = question(item)
            start = time.perf_counter()
            vector = engine.encode_query(query)
            encoded = time.perf_counter()
            ids, scores, diagnostics = reranker.retrieve(query, vector, scope, files)
            evidence, tokens, sources, composition = reranker.select(ids, scores)
            searched = time.perf_counter()
            prompt = reranker.prompt(query, evidence, direct=direct)
            finished = time.perf_counter()
            assert tokens <= MAX_CONTEXT_TOKENS and sources and all(hit["source_file"] in files for hit in sources)
            if unchanged_evidence is not None:
                previous = unchanged_evidence[i]
                anchor = "\n\n[Retrieved Evidence]\n"
                assert sources == previous["retrieved_sources"] and tokens == previous["context_tokens"]
                assert prompt.split(anchor, 1)[1] == previous["prompt"].split(anchor, 1)[1]
            adaptive_sources = sum(
                hit.get("chunk_id") in diagnostics["bridge_raw_candidates"] or
                hit.get("abstract_id") in diagnostics["bridge_summary_candidates"] for hit in sources
            )
            return {
                "task_id": f"aalcr:{variant}:{i}", "method": variant, "dataset": "aalcr",
                "question_index": i, "question_id": item["question_id"], "question": query,
                "expected_answer": item["answer"], "prompt": prompt, "prompt_sha256": sha(prompt),
                "context_tokens": tokens, "retrieved_sources": sources, "retrieval_time": finished - start,
                "query_embedding_time": encoded - start, "index_search_time": searched - encoded,
                "context_assembly_time": finished - searched,
                "retrieval_diagnostics": diagnostics | composition | {"selected_adaptive_sources": adaptive_sources},
            }

        measure(0)
        rows = []
        for i in range(len(panel)):
            rows.append(measure(i))
            if (i + 1) % 20 == 0:
                print("AALCR Bridge prepared", i + 1, flush=True)
    finally:
        engine.close()
    code = [Path(__file__), ROOT / "rag_base/bridge_long_document.py",
            ROOT / "rag_base/bridge_retrieval.py", ROOT / "rag_base/exact_bridge_recovery.py"]
    protected = protected_results()
    if direct:
        protected[str(FIRST / "prepared.json")] = digest(FIRST / "prepared.json")
    write_json(run / "prepared.json", {"rows": rows, "protected": protected, "variant": variant,
              "evidence_matches_first_retest": direct,
              "code": {str(path): digest(path) for path in code}, "corpus": corpus.identity})


def latency(rows, field):
    from numpy import percentile

    values = [row[field] for row in rows]
    return {"mean": statistics.mean(values), "p95": float(percentile(values, 95))}


def paired_gain(comparisons, other):
    import numpy as np

    differences = np.asarray([r["updated"]["rouge1"] - r[other]["rouge1"] for r in comparisons])
    rng = np.random.default_rng(42)
    draws = differences[rng.integers(0, differences.size, size=(10000, differences.size))].mean(axis=1)
    return {"mean": float(differences.mean()), "question_bootstrap_ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "wins": int((differences > 1e-10).sum()), "losses": int((differences < -1e-10).sum())}


def evaluate(run, direct, workers):
    from dotenv import load_dotenv
    from benchmark.evaluate_all_methods import evaluate_single_file

    path = run / "prepared.json"
    prepared = read_json(path)
    rows = prepared["rows"]
    assert len(rows) == 100
    for name, checksum in (prepared["protected"] | prepared["code"]).items():
        assert digest(Path(name)) == checksum, name
    load_dotenv(ROOT / ".env")
    api = SharedAPI()
    assert api.model == "deepseek-v4.1-flash" and urlsplit(api.base).hostname == "maas.tatucloud.com"
    identity = {"model": api.model, "temperature": 0, "version": prepared["variant"], "prepared_sha256": digest(path)}
    if (run / "identity.json").is_file():
        assert read_json(run / "identity.json") == identity
    write_json(run / "identity.json", identity)
    if not (run / "answer_checkpoint.json").is_file():
        generate(api, rows[:3], run, workers=3)
    checkpoint = generate(api, rows, run, workers=workers)
    predictions = []
    for row in rows:
        answer = checkpoint[row["task_id"]]
        assert sha(row["prompt"]) == row["prompt_sha256"] == answer["prompt_sha256"]
        assert abs(row["query_embedding_time"] + row["index_search_time"] + row["context_assembly_time"]
                   - row["retrieval_time"]) < 1e-8
        predictions.append({k: v for k, v in row.items() if k != "prompt"} | answer |
                           {"time": row["retrieval_time"] + answer["generation_time"]})
    prediction_path = run / "predictions.json"
    write_json(prediction_path, predictions)
    metrics = evaluate_single_file(str(prediction_path), "AALCR Bridge RAG long-document Ours")
    assert metrics["samples"] == 100 and all(math.isfinite(metrics[key]) for key in QUALITY)

    original = read_json(OUTPUT / "historical_paired.json")
    updated = compare(read_json(PANEL), {"updated": predictions}, prepared_by_method={"updated": rows})
    assert [row["question_id"] for row in updated] == [row["question_id"] for row in original]
    comparisons = [before | {"updated": after["updated"]} for before, after in zip(original, updated, strict=True)]
    paired = stats(comparisons)
    assert not paired["updated"]["outside_allowlist"]
    assert abs(paired["updated"]["rouge1"] - metrics["ROUGE-1"]) < 1e-12
    paired_path = OUTPUT / ("direct_answer_paired.json" if direct else "retest_paired.json")
    if direct:
        first = read_json(OUTPUT / "retest_paired.json")
        assert all(r["question_id"] == v["question_id"] for r, v in zip(comparisons, first, strict=True))
        comparisons = [r | {"first_retest": v["updated"]} for r, v in zip(comparisons, first, strict=True)]
    write_json(paired_path, comparisons)
    for name, checksum in prepared["protected"].items():
        assert digest(Path(name)) == checksum, name
    old_report = read_json(HISTORICAL / "report.json")["bridge"]["metrics"]
    raptor_report = next(r["metrics"] for r in read_json(RAPTOR / "report.json")["results"] if r["dataset"] == "aalcr")
    report = {"samples": len(predictions), "answers_verified": len(checkpoint), "model": api.model,
              "metrics": {key: metrics[key] for key in QUALITY}, "previous_ours": old_report,
              "raptor": raptor_report,
              "timing_boundary": "serial, query-encoding end to selected evidence, before final prompt assembly",
              "zip_stage": latency(rows, "index_search_time"), "complete_retrieval": latency(rows, "retrieval_time"),
              "paired_audit": paired, "paired_gain_vs_previous": paired_gain(comparisons, "bridge"),
              "paired_gain_vs_raptor": paired_gain(comparisons, "raptor"),
              "adaptive_source_questions": sum(r["retrieval_diagnostics"]["selected_adaptive_sources"] > 0 for r in rows),
              "protected_files_verified": len(prepared["protected"]), "protocol": prepared["variant"]}
    if direct:
        first_report = read_json(OUTPUT / "AALCR_Bridge_RAG_Quality_Retest.json")
        report["first_retest"] = first_report["metrics"]
        report["same_evidence_as_first_retest"] = len(rows)
        report["paired_gain_vs_first_retest"] = paired_gain(comparisons, "first_retest")
        report["mean_answer_words"] = {
            side: statistics.mean(len(row[side]["answer"].split()) for row in comparisons)
            for side in ("bridge", "raptor", "first_retest", "updated")
        }
    filename = "AALCR_Bridge_RAG_Direct_Answer_Retest.json" if direct else "AALCR_Bridge_RAG_Quality_Retest.json"
    write_json(OUTPUT / filename, report)
    print(report, flush=True)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = OUTPUT / DIRECT if args.direct else FIRST
    run.mkdir(parents=True, exist_ok=True)
    with (run / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "prepare":
            prepare(run, args.direct)
        else:
            evaluate(run, args.direct, args.workers)


if __name__ == "__main__":
    main()
