"""Score only after all parent-ranked prompts have been frozen and answered."""

from statistics import mean
import math
import re

import numpy as np
from rouge_score.rouge_scorer import RougeScorer

from benchmark.evaluate_all_methods import evaluate_single_file, extract_answer_from_text
from benchmark.run_bridge_coverage import GENERATION, MODEL
from benchmark.run_bridge_fact_spans import baseline_record
from benchmark.run_bridge_parent_navigation import OUT, V7, baseline_prepared
from benchmark.run_zip_entity_study import QUALITY
from benchmark.same_api_common import read_json, write_json, sha
from rag_base.bridge_coverage import HEADING, terms


SCORER = RougeScorer(["rouge1"], use_stemmer=True)
META_LINE = re.compile(r"^\[Chunk (?:ID: )?C\d+ \| .*?\]\s*$")


def baseline_rows(d, name):
    data = read_json(baseline_prepared(d))
    if d in GENERATION:
        return [r for r in data["rows"] if r["method"] == name]
    return data


def content(prompt, question, dataset, baseline=False):
    marker = "[Question]" if baseline or dataset not in GENERATION else "[Target]"
    suffix = f"\n\n{marker}\n{question}"
    assert prompt.endswith(suffix)
    prior = prompt[:-len(suffix)]
    start = "[Global Background]\n" if baseline and dataset in GENERATION else HEADING
    _, found, body = prior.partition("\n\n" + start)
    assert found
    ignored = {"(none)", "[Logical Relations and Abstracts]", "[Factual Evidence]"}
    return "\n".join(line for line in body.splitlines() if line not in ignored and not META_LINE.fullmatch(line))


def comparison(new, other):
    delta = np.array(new) - np.array(other)
    draws = np.random.default_rng(42).integers(0, len(delta), (10000, len(delta)))
    return {"mean": float(delta.mean()), "ci95": np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist(),
            "wins": int((delta > 1e-10).sum()), "losses": int((delta < -1e-10).sum())}


def score(panels, answers):
    report = {"model": MODEL, "tokens": 2800, "baseline_selection": "highest archived ROUGE-1",
              "coverage": "Mean fraction of distinct reference terms absent from the query appearing in visible evidence, excluding source headers and empty target sets.",
              "timing": "Warm serial seconds from query encoding to final prompt assembly. V7 replay and V8 share measured candidate acquisition, selectors alternated. Baselines use archived full timers.",
              "panels": {}}
    for d, rows in panels.items():
        rec = baseline_record(d)
        base = read_json(rec["prediction_file"])
        prep = baseline_rows(d, rec["method"])
        old = read_json(V7 / d / "predictions.json")
        v7_prompts = read_json(V7 / d / "prepared.json")
        history = read_json(V7 / "report.json")["panels"][d]
        raw, pairs = [], []
        for i, (r, b, p, o, old_prompt) in enumerate(zip(rows, base, prep, old, v7_prompts, strict=True)):
            assert all(x["question"] == r["question"] and x["expected_answer"] == r["expected_answer"]
                       and x["question_index"] == i for x in (b, p, o, old_prompt))
            assert sha(p["prompt"]) == p["prompt_sha256"] == b["prompt_sha256"]
            assert sha(old_prompt["prompt"]) == o["prompt_sha256"]
            assert r["candidate_ids"] == old_prompt["candidate_ids"]
            v = r["v8"]
            a = answers[v["task_id"]]
            assert a["finish_reason"] == "stop" and a["response_model"] == MODEL
            assert a["prompt_sha256"] == sha(v["prompt"]) == v["prompt_sha256"]
            matched = o if r["v7_prompt_reproduced"] else (a if r["v7"]["prompt_sha256"] == v["prompt_sha256"]
                                                           else answers[r["v7"]["task_id"]])
            assert matched["prompt_sha256"] == r["v7"]["prompt_sha256"]
            raw.append({k: r[k] for k in ("question", "expected_answer", "question_index")} |
                       {k: v[k] for k in ("retrieval_time", "sources", "context_tokens", "task_id")} | a)
            q, ref = r["question"], r["expected_answer"]
            target = terms(ref) - terms(q)
            evidence = {k: content(pr["prompt"], q, d, k == "baseline")
                        for k, pr in (("v8", v), ("v7", old_prompt), ("v7_replay", r["v7"]), ("baseline", p))}
            score1 = {k: SCORER.score(ref, extract_answer_from_text(t["answer"]))["rouge1"].fmeasure
                      for k,t in (("v8", a), ("v7", o), ("v7_replay", matched), ("baseline", b))}
            pairs.append({"index": i, "rouge1": score1, "coverage": {
                k: len(target & terms(body))/len(target) if target else None for k, body in evidence.items()},
                "same_v7_prompt": r["v7"]["prompt_sha256"] == v["prompt_sha256"],
                "v7_reproduced": r["v7_prompt_reproduced"],
                "selected_set_changed": set(v["sources"]) != set(r["v7"]["sources"])})
        assert len(raw) == 100
        path = OUT / d / "predictions.json"
        write_json(path, raw)
        write_json(OUT / d / "paired.json", pairs)
        metrics = evaluate_single_file(str(path), f"{d} parent navigation")
        assert metrics["samples"] == 100 and all(math.isfinite(metrics[m]) for m in QUALITY)
        report_d = {"baseline": rec["method"], "quality": {"v8": {m: metrics[m] for m in QUALITY},
                    "v7": history["metrics"], "baseline": history["baseline_metrics"]},
                    "v7_replay_prompt_matches": sum(p["v7_reproduced"] for p in pairs),
                    "changed_prompts": sum(not p["same_v7_prompt"] for p in pairs),
                    "changed_selected_sets": sum(p["selected_set_changed"] for p in pairs)}
        scores = {k: [p["rouge1"][k] for p in pairs] for k in pairs[0]["rouge1"]}
        report_d["rouge1_paired_delta"] = {k: comparison(scores["v8"], scores[k]) for k in scores if k != "v8"}
        report_d["replayed_v7_rouge1"] = mean(scores["v7_replay"])
        fixed = [p["rouge1"]["v7_replay"] if p["same_v7_prompt"] else p["rouge1"]["v8"] for p in pairs]
        report_d["delta_reusing_identical_prompts"] = comparison(fixed, scores["v7_replay"])
        for k in ("v8", "v7", "baseline"):
            assert abs(mean(scores[k]) - report_d["quality"][k]["ROUGE-1"]) < 1e-9
        usable = [p for p in pairs if p["coverage"]["v8"] is not None]
        report_d["coverage_n"] = len(usable)
        report_d["coverage"] = {k: mean(p["coverage"][k] for p in usable) for k in scores}
        report_d["timing_s"] = {k: mean(r[k]["retrieval_time"] for r in rows) for k in ("v7","v8")}
        report_d["timing_s"]["v7_archive"] = history["retrieval_mean_s"]
        report_d["timing_s"]["baseline"] = rec.get("serial_retrieval_replay", rec.get("complete_retrieval"))["mean"]
        report_d["paired_time_delta_s"] = comparison([r["v8"]["retrieval_time"] for r in rows],
                                                      [r["v7"]["retrieval_time"] for r in rows])
        report_d["tokens"] = {k: mean(r[k]["context_tokens"] for r in rows) for k in ("v7", "v8")}
        report_d["v8_max_tokens"] = max(r["v8"]["context_tokens"] for r in rows)
        report_d["same_prompt_delta"] = {str(same): {
            "n": len(subset), "mean": mean(x["rouge1"]["v8"]-x["rouge1"]["v7_replay"] for x in subset)}
            for same in (True, False) if (subset := [p for p in pairs if p["same_v7_prompt"] == same])}
        strata = {}
        for pair in pairs:
            group = ("same_prompt" if pair["same_v7_prompt"] else
                     "different_sources" if pair["selected_set_changed"] else "order_or_grouping")
            strata.setdefault(group, []).append(pair)
        report_d["rerank_effects"] = {}
        for label, group in strata.items():
            supported = [p["coverage"]["v8"] - p["coverage"]["v7_replay"]
                         for p in group if p["coverage"]["v8"] is not None]
            report_d["rerank_effects"][label] = {
                "n": len(group), "mean_rouge1_delta": mean(p["rouge1"]["v8"] - p["rouge1"]["v7_replay"] for p in group),
                "coverage_n": len(supported), "mean_coverage_delta": mean(supported) if supported else None,
            }
        report["panels"][d] = report_d
        write_json(OUT / "report.json", report)
        print(d, report_d["quality"]["v8"], flush=True)
