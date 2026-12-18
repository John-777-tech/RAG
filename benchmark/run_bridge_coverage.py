"""Run one fixed Bridge coverage policy on all four existing benchmark panels."""

import argparse
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
from statistics import mean
import sys
import time
from urllib.parse import urlsplit
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.generation_benchmark_data import digest
from benchmark.run_generation_benchmarks import GenerationCorpus
from benchmark.run_zip_entity_study import QUALITY, STUDY, generate
from benchmark.same_api_common import Corpus, SharedAPI, aalcr_source_files, read_json, sha, write_json
from benchmark.verify_exact_bridge_recovery import configure
from rag_base.bridge_coverage import CoverageBridge, CoverageConfig
from rag_base.exact_bridge_recovery import ExactBridgeRecovery


DATASETS = ("aalcr", "medqa", "aeslc", "dart")
VERSION = "bridge-coverage-v1"
MODEL = "deepseek-v4.1-flash"
OUTPUTS = ROOT.parents[2] / "outputs"
OUTPUT = OUTPUTS / VERSION
CONFIG = CoverageConfig()
GENERATION = {
    "aeslc": "Write a concise and specific subject for the target email. Use the retrieved items as independent style examples. Use facts only from the target email.",
    "dart": "Verbalize all target triples as fluent English. Use the retrieved items as independent style examples. Preserve names, values, and relation directions in the target triples.",
}
QA = ("Answer in the language of the question using the retrieved evidence. "
      "For comparisons, use the requested entities, dates, and units. Include every requested part. "
      "If the evidence does not support an answer, state that briefly.")
CONTRACT = "\n\nReturn one line in the form **Answer:** followed by the requested output."


def panel_path(dataset):
    if dataset in GENERATION:
        return ROOT / "work/generation_benchmarks_100" / dataset / "test_panel.json"
    return STUDY / f"full_{dataset}_100_manifest.json"


def history_path(dataset):
    if dataset == "aalcr":
        return OUTPUTS / "bridge-aalcr-raptor-quality-audit/AALCR_Bridge_RAG_Direct_Answer_Retest.json"
    if dataset == "medqa":
        return OUTPUTS / "bridge-context-window-audit/medqa_ours_100_report.json"
    return OUTPUTS / "bridge-generation-quality-audit/bridge-native-generation-v1" / dataset / "report.json"


def history_metrics(dataset):
    row = read_json(history_path(dataset))
    return row["metrics_after" if dataset == "medqa" else "metrics"]


def protected_files():
    paths = [*OUTPUTS.joinpath("bridge-latest-main-table").glob("*.pdf")]
    for dataset in DATASETS:
        paths += [history_path(dataset), panel_path(dataset)]
    return {str(path): digest(path) for path in paths}


def verify_files(hashes):
    if any(digest(Path(path)) != checksum for path, checksum in hashes.items()):
        raise RuntimeError("An experimental input or historical result changed")


def code_files():
    relative = ["rag_base/bridge_coverage.py", "rag_base/query_encoding.py",
                "rag_base/bridge_retrieval.py", "rag_base/exact_bridge_recovery.py",
                "benchmark/same_api_common.py", "benchmark/run_zip_entity_study.py"]
    return {str(path): digest(path) for path in [Path(__file__), *(ROOT / path for path in relative)]}


def subject(item, dataset):
    return item["input"] if dataset in GENERATION else item["prompt"]


def prepare_dataset(dataset, protected, code, bridge_config):
    import tiktoken
    from unicodedata import normalize

    panel = read_json(panel_path(dataset))
    assert len(panel) == 100
    corpus = GenerationCorpus(dataset) if dataset in GENERATION else Corpus(dataset)
    if dataset in GENERATION:
        corpus.load_vectors()
    corpus.warm_dense()
    engine = ExactBridgeRecovery(ROOT, dataset, corpus.v4_work, batch_size=2,
                                 entities_file=getattr(corpus, "entities_file", None))
    encoder = tiktoken.get_encoding("cl100k_base")
    method = CoverageBridge(corpus, engine, encoder, CONFIG)

    def measure(i):
        item = panel[i]
        query = subject(item, dataset)
        if dataset == "aalcr":
            scope = f"{item['document_category']}/{item['document_set_id']}"
            allowed = aalcr_source_files(item)
        else:
            scope, allowed = "", None
        start = time.perf_counter()
        encoded = method.encode(query)
        queried = time.perf_counter()
        context, tokens, ids, diagnostics = method.retrieve(query, encoded, scope, allowed)
        searched = time.perf_counter()
        prompt = GENERATION.get(dataset, QA) + "\n\n" + context + "\n\n[Target]\n" + query + CONTRACT
        finished = time.perf_counter()
        assert len(ids) > 0 and 0 < tokens <= CONFIG.max_context_tokens
        assert len(encoder.encode(context, disallowed_special=())) == tokens
        assert prompt.endswith("\n\n[Target]\n" + query + CONTRACT)
        selected = [corpus.metadata[cid] for cid in ids]
        if allowed and any(normalize("NFC", row["source_file"]) not in allowed for row in selected):
            raise RuntimeError("Selected evidence escaped the supplied source list")
        return {"task_id": f"{dataset}:{VERSION}:{i}", "dataset": dataset, "question_index": i,
                "question": query, "expected_answer": item["answer"], "prompt": prompt, "prompt_sha256": sha(prompt),
                "sources": ids, "context_tokens": tokens, "encode_s": queried - start,
                "search_s": searched - queried, "prompt_s": finished - searched,
                "retrieval_time": finished - start, **diagnostics}

    try:
        sample = [measure(i) for i in (0, 49, 99)]
        assert any(row["bridge_candidate_count"] for row in sample)
        print(dataset, "smoke", [(r["facets"], r["selected_count"], r["context_tokens"]) for r in sample], flush=True)
        rows = []
        for i in range(100):
            rows.append(measure(i))
            if len(rows) % 25 == 0:
                print(dataset, "prepared", len(rows), flush=True)
        assert all(rows[r["question_index"]]["prompt_sha256"] == r["prompt_sha256"] for r in sample)
    finally:
        engine.close()
    verify_files(protected | code)
    write_json(OUTPUT / dataset / "prepared.json", {
        "version": VERSION, "selection_config": asdict(CONFIG), "bridge_config": bridge_config,
        "panel_sha256": digest(panel_path(dataset)), "corpus": corpus.identity,
        "protected": protected, "code": code, "rows": rows,
    })


def evaluate(datasets, workers):
    import numpy as np
    from benchmark.evaluate_all_methods import evaluate_single_file

    api = SharedAPI()
    if api.model != MODEL or urlsplit(api.base).hostname != "maas.tatucloud.com":
        raise RuntimeError("Expected the same DeepSeek model and endpoint as the previous reports")
    data = {dataset: read_json(OUTPUT / dataset / "prepared.json") for dataset in datasets}
    for dataset, artifact in data.items():
        assert artifact["version"] == VERSION and artifact["selection_config"] == asdict(CONFIG)
        assert artifact["panel_sha256"] == digest(panel_path(dataset))
        assert artifact["code"] == code_files()
        verify_files(artifact["protected"])
    assert all(item["bridge_config"] == next(iter(data.values()))["bridge_config"] for item in data.values())
    rows = [row for item in data.values() for row in item["rows"]]
    assert len(rows) == len(datasets) * 100
    # One checkpoint per evaluation cohort keeps independent partial runs resumable.
    run = OUTPUT if tuple(datasets) == DATASETS else OUTPUT / "-".join(datasets)
    run.mkdir(parents=True, exist_ok=True)
    answers = generate(api, rows, run, workers)
    def latency(rows, field):
        values = [row[field] for row in rows]
        return {"mean": mean(values), "p95": float(np.percentile(values, 95))}

    report = {}
    for dataset, item in data.items():
        predictions = []
        for row in item["rows"]:
            answer = answers[row["task_id"]]
            assert answer["finish_reason"] == "stop" and answer["prompt_sha256"] == sha(row["prompt"])
            predictions.append({key: value for key, value in row.items() if key != "prompt"} |
                               answer | {"time": row["retrieval_time"] + answer["generation_time"]})
        path = OUTPUT / dataset / "predictions.json"
        write_json(path, predictions)
        score = evaluate_single_file(str(path), f"{dataset} Bridge coverage (shared configuration)")
        current = {metric: score[metric] for metric in QUALITY}
        assert score["samples"] == 100 and all(math.isfinite(value) for value in current.values())
        previous = history_metrics(dataset)
        report[dataset] = {"samples": len(predictions), "metrics": current, "previous_ours_metrics": previous,
                           "delta": {metric: current[metric] - previous[metric] for metric in QUALITY},
                           "complete_retrieval_s": latency(predictions, "retrieval_time"),
                           "search_stage_s": latency(predictions, "search_s"),
                           "mean_context_tokens": mean(r["context_tokens"] for r in predictions),
                           "bridge_selected_questions": sum(r["selected_from_bridge"] > 0 for r in predictions)}
        verify_files(item["protected"] | item["code"])
        write_json(run / "report.json", {"model": api.model, "version": VERSION,
                   "selection_config": asdict(CONFIG), "benchmarks": report})
        print(dataset, report[dataset], flush=True)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--workers", type=int, default=20)
    cli = parser.parse_args()
    assert len(set(cli.dataset)) == len(cli.dataset)
    configuration = configure()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    with (OUTPUT / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cli.stage == "prepare":
            protected, code = protected_files(), code_files()
            for dataset in cli.dataset:
                prepare_dataset(dataset, protected, code, configuration["bridge_config"])
        else:
            evaluate(cli.dataset, cli.workers)


if __name__ == "__main__":
    main()
