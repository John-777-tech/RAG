"""Paired four-panel study of passage grouping and answer rendering. Archives are read only."""

import argparse
import fcntl
from pathlib import Path
import random
from statistics import mean
import time
from unicodedata import normalize
import warnings

import numpy as np

from benchmark.run_bridge_coverage import (
    CONFIG, DATASETS, GENERATION, OUTPUTS, MODEL, ROOT, panel_path, subject, verify_files,
)
from benchmark.run_bridge_expansion import reference_overlap
from benchmark.run_bridge_fact_spans import OUTPUT as V6, api_client, baseline_record
from benchmark.run_generation_benchmarks import GenerationCorpus
from benchmark.run_zip_entity_study import QUALITY, generate
from benchmark.same_api_common import Corpus, aalcr_source_files, read_json, sha, write_json
from benchmark.generation_benchmark_data import digest
from benchmark.verify_exact_bridge_recovery import configure
from rag_base.bridge_coverage import HEADING
from rag_base.bridge_evidence_groups import CoherentBridge, render_answer
from rag_base.exact_bridge_recovery import ExactBridgeRecovery


OUT = OUTPUTS / "bridge-evidence-groups-v7"
# Fixed before inspecting new outputs. The same positions index different questions on each panel.
CONTROL = sorted(random.Random(20261218).sample(range(100), 10))


def control_context(prior, query):
    prompt = prior["prompt"]
    assert sha(prompt) == prior["prompt_sha256"]
    before, marker, tail = prompt.partition(HEADING)
    body, end, target = tail.rpartition("\n\n[Target]\n")
    assert before and marker and end and target.startswith(query)
    return HEADING + body


def task(dataset, i, arm, prompt):
    key = sha(prompt)
    return {"task_id": f"{dataset}:{arm}:{i}:{key}", "prompt": prompt, "prompt_sha256": key}


def prepare(dataset):
    import tiktoken

    panel = read_json(panel_path(dataset))
    archived = read_json(V6 / dataset / "prepared.json")["rows"]
    assert len(panel) == len(archived) == 100
    corpus = GenerationCorpus(dataset) if dataset in GENERATION else Corpus(dataset)
    if dataset in GENERATION:
        corpus.load_vectors()
    corpus.warm_dense()
    engine = ExactBridgeRecovery(ROOT, dataset, corpus.v4_work, batch_size=2,
                                 entities_file=getattr(corpus, "entities_file", None))
    encoding = tiktoken.get_encoding("cl100k_base")
    method = CoherentBridge(corpus, engine, encoding, CONFIG)

    def one(i):
        item, prior = panel[i], archived[i]
        query = subject(item, dataset)
        assert prior["index"] == i and (query, item["answer"]) == (prior["question"], prior["expected_answer"])
        allowed = aalcr_source_files(item) if dataset == "aalcr" else None
        scope = f"{item['document_category']}/{item['document_set_id']}" if dataset == "aalcr" else ""
        start = time.perf_counter()
        enc = method.encode(query)
        context, tokens, sources, diag = method.retrieve(
            query, enc, scope, allowed, examples=dataset in GENERATION, candidate_ids=prior["candidate_ids"])
        prompt = render_answer(dataset, context, query)
        elapsed = time.perf_counter() - start
        assert diag["candidate_ids"] == prior["candidate_ids"] and set(sources) <= set(prior["candidate_ids"])
        assert allowed is None or all(normalize("NFC", corpus.metadata[c]["source_file"]) in allowed for c in sources)
        assert len(encoding.encode(context, disallowed_special=())) == tokens <= CONFIG.max_context_tokens
        row = {"question_index": i, "question": query, "expected_answer": item["answer"], "sources": sources,
               "context_tokens": tokens, "retrieval_time": elapsed, **diag, **task(dataset, i, "groups", prompt)}
        if i in CONTROL:
            original = control_context(prior["repaired"], query)
            assert len(encoding.encode(original, disallowed_special=())) == prior["repaired"]["context_tokens"]
            row["control"] = task(dataset, i, "instruction", render_answer(dataset, original, query))
        return row

    try:
        warm = one(0)
        rows = [one(i) for i in range(100)]
        assert warm["prompt_sha256"] == rows[0]["prompt_sha256"]
    finally:
        engine.close()
    write_json(OUT / dataset / "prepared.json", rows)
    print(dataset, "prepared", len(rows), "mean evidence tokens", mean(r["context_tokens"] for r in rows), flush=True)


def protect():
    paths = [V6 / "report.json", Path(__file__), ROOT / "rag_base/bridge_evidence_groups.py",
             ROOT / "rag_base/bridge_long_document.py", ROOT / "rag_base/bridge_native_generation.py"]
    paths.extend((OUTPUTS / "bridge-latest-main-table").glob("*.pdf"))
    for dataset in DATASETS:
        paths.extend((panel_path(dataset), V6 / dataset / "prepared.json", V6 / dataset / "repaired_predictions.json",
                      Path(baseline_record(dataset)["prediction_file"])))
    return {str(p): digest(p) for p in paths}


def answer(rows_by_dataset):
    jobs = []
    for rows in rows_by_dataset.values():
        for row in rows:
            jobs.append({k: row[k] for k in ("task_id", "prompt_sha256", "prompt")})
            if "control" in row:
                jobs.append(row["control"])
    api = api_client()
    gate = [job for rows in rows_by_dataset.values() for job in (rows[0],)]
    if not (OUT / "answer_checkpoint.json").exists():
        checked = generate(api, gate, OUT, 4)
        assert all(x["finish_reason"] == "stop" for x in checked.values())
    answers = generate(api, jobs, OUT, 16)
    assert len(answers) == len(jobs) == 440
    return answers


def score(all_rows, answers):
    from rouge_score.rouge_scorer import RougeScorer
    from benchmark.evaluate_all_methods import evaluate_single_file, extract_answer_from_text
    from rag_base.bridge_coverage import terms

    scorer = RougeScorer(["rouge1"], use_stemmer=True)

    def rouge(row):
        return scorer.score(row["expected_answer"], extract_answer_from_text(row["answer"]))["rouge1"].fmeasure

    def comparison(left, right):
        delta = np.asarray(left) - np.asarray(right)
        indices = np.random.default_rng(42).integers(0, len(delta), size=(10000, len(delta)))
        return {"delta": float(delta.mean()), "ci95": np.percentile(delta[indices].mean(axis=1), [2.5, 97.5]).tolist(),
                "wins": int((delta > 1e-10).sum()), "losses": int((delta < -1e-10).sum())}

    result = {"model": MODEL, "context_budget": CONFIG.max_context_tokens, "control_indices": CONTROL,
              "panels": {}}
    for dataset, rows in all_rows.items():
        prior = read_json(V6 / dataset / "repaired_predictions.json")
        best = baseline_record(dataset)
        baseline = read_json(best["prediction_file"])
        new, controls, coverage, per_question = [], [], [], []
        for i, (row, old, other) in enumerate(zip(rows, prior, baseline, strict=True)):
            assert (row["question"], row["expected_answer"]) == (old["question"], old["expected_answer"]) == (
                other["question"], other["expected_answer"])
            response = answers[row["task_id"]]
            assert sha(row["prompt"]) == response["prompt_sha256"] and response["finish_reason"] == "stop"
            pred = {k: row[k] for k in ("question", "expected_answer", "question_index", "sources",
                                         "context_tokens", "retrieval_time")} | response
            new.append(pred)
            context = row["prompt"].split(HEADING, 1)[1].rsplit("\n\n[Target]\n" if dataset in GENERATION
                                                               else "\n\n[Question]\n", 1)[0]
            overlap = reference_overlap({"question": row["question"], "expected_answer": row["expected_answer"],
                                         "v7": {"prompt": HEADING + context + "\n\n[Target]\n"}}, "v7")
            if overlap is not None:
                coverage.append(overlap)
            record = {"index": i, "v6": rouge(old), "v7": rouge(pred), "baseline": rouge(other),
                      "reference_term_overlap": overlap}
            if i in CONTROL:
                control = answers[row["control"]["task_id"]]
                assert control["prompt_sha256"] == row["control"]["prompt_sha256"] and control["finish_reason"] == "stop"
                ctr = rouge(pred | control)
                controls.append((rouge(old), ctr, rouge(pred)))
                record["instruction_only"] = ctr
            per_question.append(record)
        write_json(OUT / dataset / "paired.json", per_question)
        path = OUT / dataset / "predictions.json"
        write_json(path, new)
        metrics = evaluate_single_file(str(path), f"{dataset} coherent evidence")
        assert metrics["samples"] == 100 and all(np.isfinite(metrics[m]) for m in QUALITY)
        assert abs(mean(rouge(r) for r in new) - metrics["ROUGE-1"]) < 1e-10
        old, ctr, new_subset = zip(*controls)
        result["panels"][dataset] = {
            "metrics": {m: metrics[m] for m in QUALITY}, "baseline": best["method"],
            "baseline_metrics": {m: best["metrics"][m] for m in QUALITY},
            "v7_minus_v6": comparison([rouge(r) for r in new], [rouge(r) for r in prior]),
            "v7_minus_baseline": comparison([rouge(r) for r in new], [rouge(r) for r in baseline]),
            "retrieval_mean_s": mean(r["retrieval_time"] for r in new),
            "evidence_tokens": mean(r["context_tokens"] for r in new),
            "reference_overlap": mean(coverage) if coverage else None, "reference_overlap_n": len(coverage),
            "mean_answer_words": mean(len(extract_answer_from_text(r["answer"]).split()) for r in new),
            "control_n": len(controls), "control_mean_r1": [mean(seq) for seq in (old, ctr, new_subset)],
            "instruction_delta": comparison(ctr, old), "selection_delta": comparison(new_subset, ctr)}
        write_json(OUT / "report.json", result)
        print(dataset, result["panels"][dataset], flush=True)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "answer", "score"))
    args = parser.parse_args()
    configure()
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protected = protect()
        manifest = OUT / "manifest.json"
        if manifest.exists():
            assert read_json(manifest) == protected
        else:
            assert args.stage == "prepare"
            write_json(manifest, protected)
        if args.stage == "prepare":
            for dataset in DATASETS:
                if not (OUT / dataset / "prepared.json").exists():
                    prepare(dataset)
        else:
            all_rows = {d: read_json(OUT / d / "prepared.json") for d in DATASETS}
            if args.stage == "answer":
                answer(all_rows)
            else:
                score(all_rows, read_json(OUT / "answer_checkpoint.json"))
        verify_files(protected)


if __name__ == "__main__":
    main()
