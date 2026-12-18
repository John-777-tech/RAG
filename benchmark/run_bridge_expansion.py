"""Compare fixed, adaptive, and one-round evidence expansion on the same panels."""

import argparse
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
from statistics import mean
import sys
from urllib.parse import urlsplit
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from benchmark.generation_benchmark_data import digest
from benchmark.run_bridge_coverage import DATASETS, MODEL, OUTPUT as FIXED, OUTPUTS, verify_files
from benchmark.run_bridge_coverage_adaptive import (
    ARMS as CONTROLS, OUTPUT as ADAPTIVE, code_identity, distribution, prepare, protected,
)
from benchmark.run_zip_entity_study import QUALITY, generate
from benchmark.same_api_common import SharedAPI, read_json, sha, write_json
from benchmark.verify_exact_bridge_recovery import configure
from rag_base.bridge_coverage import HEADING, terms
from rag_base.bridge_expansion import ExpansionConfig


OUTPUT = OUTPUTS / "bridge-coverage-expansion-v3"
ARMS = (*CONTROLS, "expanded")
EXPANSION = ExpansionConfig()


def inputs():
    paths = [ADAPTIVE / name for name in ("report.json", "answer_checkpoint.json", "evidence_audit.json")]
    for dataset in DATASETS:
        paths += [ADAPTIVE / dataset / name for name in ("prepared.json", "fixed_predictions.json",
                                                        "adaptive_predictions.json")]
    return protected() | {str(path): digest(path) for path in paths}


def implementation():
    paths = [Path(__file__), ROOT / "rag_base/bridge_expansion.py"]
    return code_identity() | {str(path): digest(path) for path in paths}


def reference_overlap(row, arm):
    query_terms = terms(row["question"])
    extra = terms(row["expected_answer"]) - query_terms
    if not extra:
        return None
    context = row[arm]["prompt"].split(HEADING, 1)[1].rsplit("\n\n[Target]\n", 1)[0]
    clean = "\n".join(line for line in context.splitlines() if not line.startswith("[Chunk C"))
    return len(extra & terms(clean)) / len(extra)


def summarize(dataset, rows, new_answers, control_answers, archive, exact_controls):
    from benchmark.evaluate_all_methods import evaluate_single_file, extract_answer_from_text
    from rouge_score.rouge_scorer import RougeScorer

    directory = OUTPUT / dataset
    metrics = {}
    predictions = {}
    for arm in ARMS:
        pred, coverage = [], []
        for i, row in enumerate(rows):
            trial = row[arm]
            hashes = control_answers[(dataset, i)]
            key = trial["prompt_sha256"]
            answer = hashes.get(key) or new_answers[f"{dataset}:expansion:{i}:{key}"]
            assert answer["prompt_sha256"] == sha(trial["prompt"]) == key
            assert answer["response_model"] == MODEL and answer["finish_reason"] == "stop"
            pred.append({key: value for key, value in trial.items() if key != "prompt"} | answer |
                        {"question_index": i, "expected_answer": row["expected_answer"], "question": row["question"],
                         "retrieval_time": trial["complete_s"], "archive_answer_reused": key in hashes})
            measure = reference_overlap(row, arm)
            if measure is not None:
                coverage.append(measure)
        path = directory / f"{arm}_predictions.json"
        write_json(path, pred)
        predictions[arm] = pred
        if arm in CONTROLS and exact_controls[arm] == len(rows):
            score = archive[arm]["metrics"]
        else:
            scored = evaluate_single_file(str(path), f"{dataset} Bridge one-round expansion")
            assert scored["samples"] == 100
            score = {metric: scored[metric] for metric in QUALITY}
            assert all(math.isfinite(value) for value in score.values())
        metrics[arm] = {
            "metrics": score, "complete_retrieval_s": distribution([r["complete_s"] for r in pred]),
            "facet_support": mean(r["facet_support"] for r in pred),
            "semantic_support": mean(r["semantic_support"] for r in pred),
            "query_term_coverage": mean(r["query_term_coverage"] for r in pred),
            "reference_term_overlap_proxy": mean(coverage) if coverage else None,
            "reference_term_overlap_samples": len(coverage),
            "mean_context_tokens": mean(r["context_tokens"] for r in pred),
            "mean_passages": mean(len(r["sources"]) for r in pred),
            "archive_answers_reused": sum(r["archive_answer_reused"] for r in pred),
        }

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    def rouge(rows):
        return np.asarray([scorer.score(r["expected_answer"], extract_answer_from_text(r["answer"]))
                           ["rouge1"].fmeasure for r in rows])

    changes = {}
    expanded_score = rouge(predictions["expanded"])
    rng = np.random.default_rng(42)
    sample = rng.integers(0, len(rows), size=(10000, len(rows)))
    for arm in CONTROLS:
        diff = expanded_score - rouge(predictions[arm])
        delta = {metric: metrics["expanded"]["metrics"][metric] - metrics[arm]["metrics"][metric] for metric in QUALITY}
        assert math.isclose(diff.mean(), delta["ROUGE-1"], abs_tol=1e-10)
        changes[arm] = {"delta": delta, "rouge1_delta_ci95": np.percentile(diff[sample].mean(axis=1), [2.5, 97.5]).tolist()}
    triggered = [r["expanded"] for r in rows if r["expanded"]["triggered"]]
    accepted = [r for r in rows if r["expanded"]["accepted"]]
    return {"samples": len(rows), **metrics, "delta_vs": changes, "expansion_triggered": len(triggered),
            "expansion_accepted": len(accepted),
            "triggered_followup_s": distribution([r["followup_s"] for r in triggered]) if triggered else None,
            "new_selected_passages": sum(len(set(r["expanded"]["sources"]) - set(r["candidate_ids"])) for r in accepted)}


def evaluate(workers):
    api = SharedAPI()
    if api.model != MODEL or urlsplit(api.base).hostname != "maas.tatucloud.com":
        raise RuntimeError("The comparison requires the same DeepSeek API")
    before = read_json(FIXED / "answer_checkpoint.json")
    adaptive = read_json(ADAPTIVE / "answer_checkpoint.json")
    archive = read_json(ADAPTIVE / "report.json")["benchmarks"]
    checks, answers, pending = {}, {}, {}
    drift = {}
    frozen = inputs()
    code = implementation()
    for dataset in DATASETS:
        data = read_json(OUTPUT / dataset / "prepared.json")
        # The entry point can improve how answers are compared without changing
        # the evidenced retrieval code, parameters, or already prepared prompts.
        driver = str(Path(__file__))
        assert {key: value for key, value in data["code"].items() if key != driver} == {
            key: value for key, value in code.items() if key != driver
        }
        assert data["protected"] == frozen
        assert data["expansion"] == asdict(EXPANSION)
        old = read_json(ADAPTIVE / dataset / "prepared.json")["rows"]
        checks[dataset] = data["rows"]
        drift[dataset] = {"candidate_pool_differences": 0, "archive_control_matches": dict.fromkeys(CONTROLS, 0)}
        assert [r["index"] for r in old] == [r["index"] for r in checks[dataset]] == list(range(100))
        for i, (row, previous) in enumerate(zip(checks[dataset], old, strict=True)):
            assert row["question"] == previous["question"] and row["expected_answer"] == previous["expected_answer"]
            drift[dataset]["candidate_pool_differences"] += row["candidate_ids"] != previous["candidate_ids"]
            control = before[f"{dataset}:bridge-coverage-v1:{i}"]
            alternative = adaptive[f"{dataset}:adaptive-study:{i}:{previous['adaptive']['prompt_sha256']}"]
            for arm, answer in zip(CONTROLS, (control, alternative), strict=True):
                assert answer["prompt_sha256"] == previous[arm]["prompt_sha256"]
                drift[dataset]["archive_control_matches"][arm] += row[arm]["prompt_sha256"] == answer["prompt_sha256"]
            answers[(dataset, i)] = {entry["prompt_sha256"]: entry for entry in (control, alternative)}
            trial = row["expanded"]
            assert trial["accepted"] or trial["prompt"] == row["adaptive"]["prompt"]
            for arm in ARMS:
                item = row[arm]
                key = item["prompt_sha256"]
                if key not in answers[(dataset, i)]:
                    task = f"{dataset}:expansion:{i}:{key}"
                    pending[task] = {"task_id": task, "prompt_sha256": key, "prompt": item["prompt"]}
    print("Archive comparison", drift, "new distinct prompts", len(pending), flush=True)
    fresh = generate(api, list(pending.values()), OUTPUT, workers) if pending else {}
    result = {"model": api.model, "max_context_tokens": 2800, "expansion": asdict(EXPANSION),
              "new_api_answers": len(fresh), "benchmarks": {}}
    for dataset, rows in checks.items():
        result["benchmarks"][dataset] = summarize(
            dataset, rows, fresh, answers, archive[dataset], drift[dataset]["archive_control_matches"],
        ) | drift[dataset]
        write_json(OUTPUT / "report.json", result)
        print(dataset, "ROUGE-1", [result["benchmarks"][dataset][arm]["metrics"]["ROUGE-1"] for arm in ARMS],
              "expanded", result["benchmarks"][dataset]["expansion_accepted"], flush=True)
    verify_files(frozen | code)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    settings = configure()["bridge_config"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    with (OUTPUT / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "prepare":
            frozen, code = inputs(), implementation()
            for dataset in DATASETS:
                prepare(dataset, frozen, code, settings, output=OUTPUT, expansion=EXPANSION)
        else:
            evaluate(args.workers)


if __name__ == "__main__":
    main()
