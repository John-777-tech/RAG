"""Compare completed Ours runs on exactly matching questions/references."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.diagnose_bridge_decline import describe


def main():
    old = json.loads((ROOT / "benchmark/results/optimized_bridge_adaptive/optimized_bridge_metrics.json").read_text())
    new = json.loads((ROOT / "benchmark/results/bridge_v4/optimized_bridge_metrics.json").read_text())
    if not new["metadata"].get("passed"):
        raise RuntimeError("Cannot compare an unfinished formal experiment")
    report = {"interpretation": "Same-cohort Ours comparison; changes include weighted summaries, entity-local fingerprints, provenance, bounded adaptive traversal and answer contract. This is not an individual-component ablation.", "datasets": []}
    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore", "平均检索时间(秒)"]
    for dataset in ("aalcr", "medqa"):
        before = next(row for row in old["results"] if row["dataset"] == dataset)
        after = next(row for row in new["results"] if row["dataset"] == dataset)
        previous_file = ROOT / f"benchmark/results/optimized_bridge_adaptive/{dataset}_full_adaptive_{100 if dataset == 'aalcr' else 1000}_vector-score-v2.json"
        current_file = ROOT / after["prediction_file"]
        previous, current = [json.loads(path.read_text()) for path in (previous_file, current_file)]
        def cohort(rows):
            return sorted((row["question"], json.dumps(row.get("expected_answer"), sort_keys=True)) for row in rows)
        if cohort(previous) != cohort(current):
            raise RuntimeError(f"{dataset}: changed question/reference cohort")
        report["datasets"].append({"dataset": dataset, "identical_questions_and_references": True, "samples": len(current),
            "metrics": {key: {"prior": before[key], "v4": after[key], "delta": after[key] - before[key]} for key in metrics},
            "prior_diagnostics": describe(previous), "v4_diagnostics": describe(current),
            "actual_depth_counts": next(d["actual_depth_counts"] for d in new["metadata"]["datasets"] if d["dataset"] == dataset)})
    path = ROOT / "work/v4_run/prior_ours_comparison.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
