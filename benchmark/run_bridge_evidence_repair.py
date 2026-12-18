"""Compare first-pool evidence repair with the archived adaptive Bridge policy."""

import argparse
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
from statistics import mean
from urllib.parse import urlsplit
import warnings

import numpy as np

from benchmark.generation_benchmark_data import digest
from benchmark.run_bridge_coverage import CONFIG, DATASETS, MODEL, OUTPUTS, verify_files
from benchmark.run_bridge_coverage_adaptive import OUTPUT as ADAPTIVE, code_identity, distribution, prepare
from benchmark.run_bridge_expansion import OUTPUT as EXPANSION, inputs as previous_inputs, reference_overlap
from benchmark.run_zip_entity_study import QUALITY, generate
from benchmark.same_api_common import SharedAPI, read_json, sha, write_json
from benchmark.verify_exact_bridge_recovery import configure
from rag_base.bridge_evidence_repair import EvidenceRepairConfig


OUTPUT = OUTPUTS / "bridge-evidence-repair-v4"
DIRECT_OUTPUT = OUTPUTS / "bridge-direct-evidence-v5"
ARMS = ("adaptive", "repaired")
REPAIR = EvidenceRepairConfig()


def inputs():
    paths = [EXPANSION / name for name in ("report.json", "answer_checkpoint.json")]
    paths += [EXPANSION / dataset / name for dataset in DATASETS
              for name in ("prepared.json", "expanded_predictions.json")]
    return previous_inputs() | {str(path): digest(path) for path in paths}


def implementation():
    module = Path(__file__).resolve().parents[1] / "rag_base/bridge_evidence_repair.py"
    paths = (Path(__file__).resolve(), module)
    return code_identity() | {str(path): digest(path) for path in paths}


def frozen_panel(dataset):
    data = read_json(ADAPTIVE / dataset / "prepared.json")
    assert data["max_context_tokens"] == CONFIG.max_context_tokens
    assert data.get("expansion") is None
    return data["rows"]


def summarize(dataset, rows, archived_answers, fresh, archived_metrics, *, output=OUTPUT, earlier=None):
    from benchmark.evaluate_all_methods import evaluate_single_file, extract_answer_from_text
    from rouge_score.rouge_scorer import RougeScorer

    scores, predictions = {}, {}
    for arm in ARMS:
        results = []
        for i, row in enumerate(rows):
            evidence = row[arm]
            prompt_hash = evidence["prompt_sha256"]
            archived = archived_answers[i].get(prompt_hash)
            reused = archived is not None
            answer = archived if reused else fresh[task_id(dataset, i, prompt_hash)]
            assert answer["prompt_sha256"] == sha(evidence["prompt"]) == prompt_hash
            assert answer["response_model"] == MODEL and answer["finish_reason"] == "stop"
            results.append(
                {key: value for key, value in evidence.items() if key != "prompt"} | answer |
                {"question_index": i, "question": row["question"], "expected_answer": row["expected_answer"],
                 "retrieval_time": evidence["complete_s"], "archive_answer_reused": reused}
            )
        predictions[arm] = results
        path = output / dataset / f"{arm}_predictions.json"
        write_json(path, results)
        if all(r["prompt_sha256"] == next(iter(archived_answers[i])) for i, r in enumerate(results)):
            metrics = archived_metrics
        else:
            evaluation = evaluate_single_file(str(path), f"{dataset} {arm} evidence selection")
            assert evaluation["samples"] == len(rows)
            metrics = {key: evaluation[key] for key in QUALITY}
        assert all(math.isfinite(value) for value in metrics.values())
        overlap = [value for row in rows if (value := reference_overlap(row, arm)) is not None]
        scores[arm] = {
            "metrics": metrics,
            "complete_retrieval_s": distribution([r["complete_s"] for r in results]),
            "selection_s": distribution([r["select_s"] for r in results]),
            "facet_support": mean(r["facet_support"] for r in results),
            "semantic_support": mean(r["semantic_support"] for r in results),
            "query_term_coverage": mean(r["query_term_coverage"] for r in results),
            "reference_term_overlap_proxy": mean(overlap) if overlap else None,
            "reference_term_overlap_samples": len(overlap),
            "context_tokens": distribution([r["context_tokens"] for r in results]),
            "max_context_tokens": max(r["context_tokens"] for r in results),
            "api_input_tokens": distribution([r["usage"]["prompt_tokens"] for r in results]),
            "mean_passages": mean(len(r["sources"]) for r in results),
            "archive_answers_reused": sum(r["archive_answer_reused"] for r in results),
        }

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    def rouge(rows):
        return np.asarray([scorer.score(r["expected_answer"], extract_answer_from_text(r["answer"]))
                           ["rouge1"].fmeasure for r in rows])

    rng = np.random.default_rng(42)
    sample = rng.integers(0, len(rows), size=(10000, len(rows)))
    after = rouge(predictions["repaired"])

    def compare(before, quality):
        changes = after - rouge(before)
        delta = {key: scores["repaired"]["metrics"][key] - quality[key] for key in QUALITY}
        assert math.isclose(changes.mean(), delta["ROUGE-1"], abs_tol=1e-10)
        return {"delta": delta, "rouge1_delta_ci95": np.percentile(changes[sample].mean(axis=1), [2.5, 97.5]).tolist()}

    repairs = [r["repaired"] for r in rows]
    comparison = compare(predictions["adaptive"], scores["adaptive"]["metrics"])
    if earlier is not None:
        path = OUTPUT / dataset / "repaired_predictions.json"
        baseline = read_json(path)
        assert all(new["question"] == old["question"] and new["expected_answer"] == old["expected_answer"]
                   for new, old in zip(rows, baseline, strict=True))
        comparison["versus_previous_repair"] = compare(baseline, earlier["repaired"]["metrics"])
        comparison["direct_support_before"] = mean(r["direct_support_before"] for r in repairs)
        comparison["direct_support_after"] = mean(r["direct_support_after"] for r in repairs)
    return {"samples": len(rows), **scores, **comparison,
            "candidate_pools_replayed": sum(r["candidate_replayed"] for r in rows),
            "changed_prompts": sum(r["adaptive"]["prompt_sha256"] != r["repaired"]["prompt_sha256"] for r in rows),
            "passages_added": sum(r["added"] for r in repairs),
            "passages_replaced": sum(r["replaced"] for r in repairs),
            "support_goals_unmet_before": sum(r["unmet_before"] for r in repairs),
            "support_goals_unmet_after": sum(r["unmet_after"] for r in repairs),
            "shared_candidate_s": distribution([r["candidate_s"] for r in rows]),
            "repair_s": distribution([r["repair_s"] for r in repairs])}


def task_id(dataset, index, prompt_hash):
    return f"{dataset}:evidence-repair:{index}:{prompt_hash}"


def evaluate(workers, frozen, code, *, output=OUTPUT, direct=None):
    api = SharedAPI()
    if api.model != MODEL or urlsplit(api.base).hostname != "maas.tatucloud.com":
        raise RuntimeError("Expected the previous DeepSeek API and model")
    archived = read_json(ADAPTIVE / "answer_checkpoint.json")
    metrics = read_json(ADAPTIVE / "report.json")["benchmarks"]
    earlier = read_json(OUTPUT / "report.json")["benchmarks"] if direct is not None else None
    all_rows, previous, pending = {}, {}, {}
    for dataset in DATASETS:
        data = read_json(output / dataset / "prepared.json")
        assert data["protected"] == frozen and data["code"] == code
        assert data["repair"] == asdict(REPAIR) and data["max_context_tokens"] == CONFIG.max_context_tokens
        assert data.get("direct_evidence") == (asdict(direct) if direct is not None else None)
        rows, old = data["rows"], frozen_panel(dataset)
        archived_repairs = read_json(OUTPUT / dataset / "repaired_predictions.json") if direct is not None else None
        assert [r["index"] for r in rows] == [r["index"] for r in old] == list(range(100))
        all_rows[dataset], previous[dataset] = rows, []
        for i, (row, then) in enumerate(zip(rows, old, strict=True)):
            assert row["candidate_ids"] == then["candidate_ids"]
            assert row["question"] == then["question"] and row["expected_answer"] == then["expected_answer"]
            prior_hash = then["adaptive"]["prompt_sha256"]
            prior = archived[f"{dataset}:adaptive-study:{i}:{prior_hash}"]
            assert prior["prompt_sha256"] == prior_hash
            known = {prior_hash: prior}
            if archived_repairs is not None:
                saved = archived_repairs[i]
                assert saved["question_index"] == i and saved["question"] == row["question"]
                known.setdefault(saved["prompt_sha256"], {field: saved[field] for field in prior})
            previous[dataset].append(known)
            for arm in ARMS:
                item = row[arm]
                assert set(item["sources"]) <= set(row["candidate_ids"])
                assert item["context_tokens"] <= CONFIG.max_context_tokens
                assert sha(item["prompt"]) == item["prompt_sha256"]
                assert item["prompt"].partition("\n\n[Target]\n")[2] == then["adaptive"]["prompt"].partition(
                    "\n\n[Target]\n")[2]
                if item["prompt_sha256"] not in known:
                    key = task_id(dataset, i, item["prompt_sha256"])
                    pending[key] = {"task_id": key, "prompt_sha256": item["prompt_sha256"], "prompt": item["prompt"]}
    print("New DeepSeek prompts", len(pending), flush=True)
    fresh = generate(api, list(pending.values()), output, workers) if pending else {}
    report = {"model": api.model, "max_context_tokens": CONFIG.max_context_tokens, "repair": asdict(REPAIR),
              "new_api_answers": len(fresh), "benchmarks": {}}
    if direct is not None:
        from rag_base.bridge_direct_evidence import RANKER_NAME, RANKER_REVISION

        report["direct_evidence"] = asdict(direct) | {"ranker": RANKER_NAME, "revision": RANKER_REVISION}
    for dataset, rows in all_rows.items():
        result = summarize(dataset, rows, previous[dataset], fresh, metrics[dataset]["adaptive"]["metrics"],
                           output=output, earlier=earlier[dataset] if earlier is not None else None)
        report["benchmarks"][dataset] = result
        print(dataset, "ROUGE-1", [result[arm]["metrics"]["ROUGE-1"] for arm in ARMS],
              "changed prompts", result["changed_prompts"], flush=True)
    verify_files(frozen | code)
    write_json(output / "report.json", report)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--direct-evidence", action="store_true")
    args = parser.parse_args()
    settings = configure()["bridge_config"]
    output = DIRECT_OUTPUT if args.direct_evidence else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    threads = 4 if args.direct_evidence else 1
    torch.set_num_threads(threads)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    with (output / "run.lock").open("a") as lock, threadpool_limits(threads):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen, code = inputs(), implementation()
        direct = ranker = None
        if args.direct_evidence:
            from rag_base.bridge_direct_evidence import DirectEvidenceConfig, DirectEvidenceRanker, RANKER_DIR

            direct = DirectEvidenceConfig()
            paths = [OUTPUT / "report.json", OUTPUT / "answer_checkpoint.json"]
            paths += [OUTPUT / dataset / name for dataset in DATASETS
                      for name in ("prepared.json", "adaptive_predictions.json", "repaired_predictions.json")]
            frozen.update({str(path): digest(path) for path in paths})
            module = Path(__file__).resolve().parents[1] / "rag_base/bridge_direct_evidence.py"
            code.update({str(path): digest(path) for path in [module, *RANKER_DIR.iterdir()] if path.is_file()})
            if args.stage == "prepare":
                ranker = DirectEvidenceRanker(direct)
        if args.stage == "prepare":
            for dataset in DATASETS:
                prepare(dataset, frozen, code, settings, output=output, repair=REPAIR,
                        frozen_panel=frozen_panel(dataset), ranker=ranker)
        else:
            evaluate(args.workers, frozen, code, output=output, direct=direct)


if __name__ == "__main__":
    main()
