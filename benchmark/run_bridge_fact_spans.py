"""Benchmark verbatim, aligned evidence repair on the four frozen panels."""

import argparse
from dataclasses import asdict
import fcntl
from pathlib import Path
import re
from urllib.parse import urlsplit
import warnings

from benchmark.generation_benchmark_data import digest
from benchmark.run_bridge_coverage import CONFIG, DATASETS, MODEL, OUTPUTS, verify_files
from benchmark.run_bridge_coverage_adaptive import OUTPUT as ADAPTIVE, prepare
from benchmark.run_bridge_evidence_repair import (
    ARMS, DIRECT_OUTPUT, OUTPUT as PREVIOUS, REPAIR, frozen_panel, implementation as previous_code,
    inputs as previous_inputs, summarize, task_id,
)
from benchmark.run_zip_entity_study import QUALITY, generate
from benchmark.same_api_common import SharedAPI, read_json, sha, write_json
from benchmark.verify_exact_bridge_recovery import configure
from rag_base.bridge_fact_spans import FactSpanConfig


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = OUTPUTS / "bridge-fact-spans-v6"
SMOKE = OUTPUT / "smoke"
SELECTOR = FactSpanConfig()
BASELINES = {
    "aalcr": ("raptor", ROOT / "work/raptor_collapsed_2000/full/report.json"),
    "medqa": ("raptor", ROOT / "work/raptor_collapsed_2000/full/report.json"),
    "aeslc": ("graph_entity", OUTPUTS / "bridge-latest-main-table/AESLC_DART_Benchmark_Report.json"),
    "dart": ("naive", OUTPUTS / "bridge-latest-main-table/AESLC_DART_Benchmark_Report.json"),
}


def baseline_record(dataset):
    method, path = BASELINES[dataset]
    data = read_json(path)
    results = data["results"] if "results" in data else data["datasets"][dataset]["results"]
    return next(r for r in results if r.get("dataset", dataset) == dataset and r["method"] == method)


def baseline(dataset, rows):
    result = baseline_record(dataset)
    predictions = read_json(result["prediction_file"])
    assert all((a["question"], a["expected_answer"]) == (b["question"], b["expected_answer"])
               for a, b in zip(rows, predictions, strict=True))
    return {"method": result["method"], "metrics": {key: result["metrics"][key] for key in QUALITY}}


def integrity():
    protected, code = previous_inputs(), previous_code()
    history = [folder / name for folder in (PREVIOUS, DIRECT_OUTPUT)
               for name in ("report.json", "answer_checkpoint.json")]
    history += [folder / dataset / name for folder in (PREVIOUS, DIRECT_OUTPUT) for dataset in DATASETS
                for name in ("prepared.json", "adaptive_predictions.json", "repaired_predictions.json")]
    history += [path for _, path in BASELINES.values()]
    history += [Path(baseline_record(dataset)["prediction_file"]) for dataset in DATASETS]
    protected.update({str(path): digest(path) for path in history})
    files = (Path(__file__).resolve(), ROOT / "rag_base/bridge_fact_spans.py")
    code.update({str(path): digest(path) for path in files})
    return protected, code


def api_client():
    api = SharedAPI()
    if api.model != MODEL or urlsplit(api.base).hostname != "maas.tatucloud.com":
        raise RuntimeError("Expected the archived DeepSeek API and model")
    return api


def load_rows(location, dataset, frozen, code):
    data = read_json(location / dataset / "prepared.json")
    assert data["protected"] == frozen and data["code"] == code
    assert data["fact_span"] == asdict(SELECTOR) and data["max_context_tokens"] == CONFIG.max_context_tokens
    assert data["expansion"] is None
    old = frozen_panel(dataset)
    for row in data["rows"]:
        prior = old[row["index"]]
        for field in ("question", "expected_answer", "candidate_ids"):
            assert row[field] == prior[field]
        for arm in ARMS:
            item = row[arm]
            assert set(item["sources"]) <= set(prior["candidate_ids"])
            assert item["context_tokens"] <= CONFIG.max_context_tokens
            assert sha(item["prompt"]) == item["prompt_sha256"]
            assert item["prompt"].rpartition("\n\n[Target]\n")[2] == prior["adaptive"]["prompt"].rpartition(
                "\n\n[Target]\n"
            )[2]
        assert row["repaired"]["fact_covered_before"] <= row["repaired"]["fact_covered_after"]
    return data["rows"]


def task(dataset, row, item):
    return {"task_id": task_id(dataset, row["index"], item["prompt_sha256"]),
            "prompt_sha256": item["prompt_sha256"], "prompt": item["prompt"]}


def smoke(frozen, code, settings):
    from benchmark.evaluate_all_methods import extract_answer_from_text

    prepare("aalcr", frozen, code, settings, output=SMOKE, repair=REPAIR, fact_span=SELECTOR,
            frozen_panel=frozen_panel("aalcr"), sample_indexes=(15, 93))
    rows = load_rows(SMOKE, "aalcr", frozen, code)
    first, second = (r["repaired"] for r in rows)
    assert first["fact_covered_before"] == 1 and first["fact_requirements"] == first["fact_covered_after"] == 2
    transcript = " ".join(first["prompt"].split())
    assert all(value in transcript for value in ("$34 million", "$83 million", "$37 million", "$114 million"))
    assert second["compacted_span"]["chunk_id"] in rows[1]["adaptive"]["sources"]
    assert len(second["sources"]) == 1
    assert all(value in second["prompt"] for value in ("35%", "40%"))
    assert second["fact_covered_after"] == second["fact_requirements"] > 0
    run = SMOKE / sha("".join(row["repaired"]["prompt_sha256"] for row in rows))
    answers = generate(api_client(), [task("aalcr", row, row["repaired"]) for row in rows], run, 2)
    result = {}
    for row in rows:
        item = row["repaired"]
        answer = answers[task_id("aalcr", row["index"], item["prompt_sha256"])]
        assert answer["response_model"] == MODEL and answer["finish_reason"] == "stop"
        text = extract_answer_from_text(answer["answer"])
        expected = {15: (41, 32), 93: (14,)}[row["index"]]
        assert all(re.search(rf"(?<![\d.]){number}(?:\.0+)?\s*(?:%|percent)", text, re.I)
                   for number in expected), (row["index"], text)
        result[str(row["index"])] = {"answer": text, "facts_before": item["fact_covered_before"],
                                     "facts_after": item["fact_covered_after"], "fact_spans": item["fact_spans"],
                                     "compacted_span": item.get("compacted_span"),
                                     "prompt_sha256": item["prompt_sha256"]}
    write_json(SMOKE / "verified.json", {"answers": result, "checkpoint": str(run / "answer_checkpoint.json"),
                                        "code": code, "model": MODEL})
    verify_files(frozen | code)
    print("Smoke passed", result, flush=True)


def evaluate(frozen, code, workers):
    verified = read_json(SMOKE / "verified.json")
    assert verified["code"] == code and verified["model"] == MODEL
    smoke_answers = read_json(verified["checkpoint"])
    archived = read_json(ADAPTIVE / "answer_checkpoint.json")
    report_v2 = read_json(ADAPTIVE / "report.json")["benchmarks"]
    report_v4 = read_json(PREVIOUS / "report.json")["benchmarks"]
    report_v5 = read_json(DIRECT_OUTPUT / "report.json")["benchmarks"]
    datasets, known_by_dataset, pending = {}, {}, {}
    for dataset in DATASETS:
        rows = load_rows(OUTPUT, dataset, frozen, code)
        datasets[dataset], known_by_dataset[dataset] = rows, []
        assert [r["index"] for r in rows] == list(range(100))
        old = frozen_panel(dataset)
        predictions = [read_json(folder / dataset / f"{arm}_predictions.json")
                       for folder in (PREVIOUS, DIRECT_OUTPUT) for arm in ARMS]
        for i, (row, prior) in enumerate(zip(rows, old, strict=True)):
            original = prior["adaptive"]["prompt_sha256"]
            saved = archived[f"{dataset}:adaptive-study:{i}:{original}"]
            known = {original: saved}
            for series in predictions:
                old_row = series[i]
                assert old_row["question"] == row["question"] and old_row["question_index"] == i
                known.setdefault(old_row["prompt_sha256"], {field: old_row[field] for field in saved})
            known_by_dataset[dataset].append(known)
            for arm in ARMS:
                item = row[arm]
                job = task(dataset, row, item)
                if job["task_id"] in smoke_answers:
                    known.setdefault(job["prompt_sha256"], smoke_answers[job["task_id"]])
                if job["prompt_sha256"] not in known:
                    pending[job["task_id"]] = job
    api = api_client()
    print("New DeepSeek prompts", len(pending), flush=True)
    fresh = generate(api, list(pending.values()), OUTPUT, workers) if pending else {}
    report = {"model": MODEL, "max_context_tokens": CONFIG.max_context_tokens, "selector": asdict(SELECTOR),
              "new_api_answers": len(fresh), "smoke_api_answers": len(smoke_answers), "benchmarks": {}}
    for dataset, rows in datasets.items():
        result = summarize(dataset, rows, known_by_dataset[dataset], fresh,
                           report_v2[dataset]["adaptive"]["metrics"], output=OUTPUT)
        trials = [r["repaired"] for r in rows]
        needs = sum(r["fact_requirements"] for r in trials)
        result["fact_coverage"] = {"requirements": needs, "before": sum(r["fact_covered_before"] for r in trials),
                                   "after": sum(r["fact_covered_after"] for r in trials)}
        result["historical"] = {"previous_repair": report_v4[dataset]["repaired"],
                                "direct_evidence": report_v5[dataset]["repaired"],
                                "strongest_baseline_by_rouge1": baseline(dataset, rows)}
        report["benchmarks"][dataset] = result
        print(dataset, "ROUGE-1", [result[arm]["metrics"]["ROUGE-1"] for arm in ARMS], flush=True)
    verify_files(frozen | code)
    write_json(OUTPUT / "report.json", report)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "prepare", "evaluate"))
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    settings = configure()["bridge_config"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    with (OUTPUT / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protected, code = integrity()
        if args.stage == "smoke":
            smoke(protected, code, settings)
        elif args.stage == "prepare":
            assert read_json(SMOKE / "verified.json")["code"] == code
            for dataset in DATASETS:
                prepare(dataset, protected, code, settings, output=OUTPUT, repair=REPAIR, fact_span=SELECTOR,
                        frozen_panel=frozen_panel(dataset))
        else:
            evaluate(protected, code, args.workers)


if __name__ == "__main__":
    main()
