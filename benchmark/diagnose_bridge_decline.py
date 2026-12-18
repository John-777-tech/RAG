"""Read-only diagnostics on prior predictions; never reruns a baseline."""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.evaluate_all_methods import extract_answer_from_text


def describe(rows, corpus_size=None):
    candidates = sorted(row.get("bridge_diagnostics", {}).get("candidate_chunk_count", 0) for row in rows)
    anchors = Counter(entity for row in rows for entity in row.get("bridge_diagnostics", {}).get("entities", []))
    result = {
        "samples": len(rows), "errors": sum(bool(row.get("error")) for row in rows),
        "raw_answer_mean_words": statistics.mean(len(row.get("answer", "").split()) for row in rows),
        "evaluated_answer_mean_words": statistics.mean(len(extract_answer_from_text(row.get("answer", "")).split()) for row in rows),
        "reference_mean_words": statistics.mean(len(str(row.get("expected_answer", "")).split()) for row in rows),
        "marker_extraction_rate": statistics.mean(extract_answer_from_text(row.get("answer", "")) != row.get("answer", "") for row in rows),
        "candidate_median": statistics.median(candidates), "candidate_p90": candidates[int(.9 * (len(candidates) - 1))],
        "most_common_entity_anchors": anchors.most_common(20),
    }
    if corpus_size:
        result["fraction_candidates_exceeding_80_percent_corpus"] = statistics.mean(n > .8 * corpus_size for n in candidates)
    return result


def main():
    previous = ROOT / "benchmark/results/optimized_bridge_adaptive"
    report = {"scope": "Read-only prior Ours diagnostics, not a causal ablation or a baseline rerun",
              "threshold_bug": {"threshold": .18, "minimum_positive_frequency_contribution": .30 * (1 - math.exp(-1)),
                  "finding": "The frequency term alone exceeds the pruning threshold for any entity occurring once."},
              "comparison_limitations": ["Published historical baselines use a different generator/hardware.",
                  "Local legacy MedQA files inspected have 100 samples, whereas prior adaptive Ours uses 1000 seed42.",
                  "AA100/MedQA1000 is the retained current cohort; exact paper cohort equivalence is not established.",
                  "Longer answers can depress overlap metrics; factual accuracy requires separate evidence."]}
    for name, count, size in [("aalcr", 100, 30106), ("medqa", 1000, 162309)]:
        source = previous / f"{name}_full_adaptive_{count}_vector-score-v2.json"
        report[name] = {"prediction_file": str(source.relative_to(ROOT)), **describe(json.loads(source.read_text()), size if name == "medqa" else None)}
    legacy = ROOT.parents[1] / "CFT-RAG-2025/benchmark/results/medqa_cuckoo_abstract_depth3_100.json"
    if legacy.is_file():
        rows = json.loads(legacy.read_text())
        current = json.loads((previous / "medqa_full_adaptive_1000_vector-score-v2.json").read_text())
        report["legacy_medqa_read_only"] = {**describe(rows), "question_overlap_with_prior_ours": len({r["question"] for r in rows} & {r["question"] for r in current})}
    target = ROOT / "work/v4_run/decline_diagnostics.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
