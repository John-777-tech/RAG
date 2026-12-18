"""Pair historical AESLC and DART predictions and evidence by test item."""

import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import unicodedata

from rouge_score.rouge_scorer import RougeScorer

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "work/generation_benchmarks_100"
OUTPUT = ROOT.parents[2] / "outputs/bridge-generation-quality-audit"
BASELINES = {"aeslc": "graph_entity", "dart": "naive"}
HEADINGS = re.compile(r"(?m)^\[(Global Background|Logical Relations and Abstracts|Factual Evidence)\]\n")
STOP = frozenset("a an the for is it in on of to and at as by be from with was are this that your you can will just i my we re fw fwd".split())


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def term_set(text):
    return set(words(text)) - STOP


def norm(text):
    return " ".join(words(text))


def summarize(rows, candidate):
    scores = [x[candidate]["rouge1"] - x["baseline"]["rouge1"] for x in rows]
    out = {"items": len(rows), "mean_rouge1_delta": statistics.mean(scores),
           "wins": sum(x > 1e-10 for x in scores), "losses": sum(x < -1e-10 for x in scores),
           "ties": sum(abs(x) <= 1e-10 for x in scores),
           "no_common_chunks": sum(not r["shared_chunk_ids"] for r in rows),
           "identical_outputs": sum(norm(r[candidate]["answer"]) == norm(r["baseline"]["answer"]) for r in rows)}
    for arm in (candidate, "baseline"):
        out[arm] = {
            key: statistics.mean(row[arm][key] for row in rows)
            for key in ("rouge1", "context_tokens", "answer_words", "source_only_words", "input_overlap",
                        "reference_in_input", "input_entity_mention_fraction", "predicate_recall",
                        "global_words", "logical_words", "factual_words")
        }
        out[arm]["fallback_count"] = sum(bool(row[arm]["diagnostics"].get("used_fallback")) for row in rows)
    return out


def audit(dataset, *, optimized=None):
    from benchmark.evaluate_all_methods import extract_answer_from_text

    directory = RUN / dataset
    panel = read(directory / "test_panel.json")
    train = read(directory / "train_examples.json")
    prepared = read(directory / "prepared.json")["rows"]
    checkpoint = read(directory / "answer_checkpoint.json")
    rows = {row["task_id"]: row for row in prepared}
    if optimized:
        candidate_prepared = read(optimized / "prepared.json")["rows"]
        candidate_checkpoint = read(optimized / "answer_checkpoint.json")
        rows.update({row["task_id"]: row for row in candidate_prepared})
        checkpoint.update(candidate_checkpoint)
    rouge = RougeScorer(["rouge1"], use_stemmer=True)
    result = []
    for i, item in enumerate(panel):
        query = item["input"]
        query_terms = term_set(query)
        ref_terms = term_set(item["answer"])
        query_predicates = {norm(t[1]) for t in item["triples"]}
        target_values = {norm(x) for t in item["triples"] for x in (t[0], t[2]) if norm(x)}
        entry = {"id": item["id"], "question_index": i, "input": query, "reference": item["answer"]}
        for arm, method in (("ours", "bridge_native" if optimized else "bridge_adaptive"),
                            ("baseline", BASELINES[dataset])):
            key = f"{dataset}:{method}:{i}"
            row, response = rows[key], checkpoint[key]
            assert row["example_id"] == item["id"] and row["question"] == query
            h = hashlib.sha256(row["prompt"].encode()).hexdigest()
            assert h == row["prompt_sha256"] == response["prompt_sha256"]
            assert response["response_model"] == "deepseek-v4.1-flash"
            answer = extract_answer_from_text(response["answer"])
            # Split legacy prompts at the exact target suffix so diagnostic
            # evidence never accidentally includes the evaluation input.
            ending = "\n\n[Question]\n" + query
            context = row["prompt"][:-len(ending)] if row["prompt"].endswith(ending) else row.get("example_text", "")
            sections = HEADINGS.split(context)
            body = {name: value.strip() for name, value in zip(sections[1::2], sections[2::2])}
            context_terms = term_set(" ".join(body.values()) if body else context)
            cids = [int(source["chunk_id"]) for source in row["retrieved_sources"]]
            predicates = {norm(t[1]) for cid in cids for t in train[cid]["triples"]}
            output_terms = term_set(answer)
            norm_answer = " " + norm(answer) + " "
            entry[arm] = {
                "method": method, "prompt_sha256": h, "prompt": row["prompt"], "answer": answer,
                "raw_response": response["answer"], "context_tokens": row["context_tokens"],
                "chunk_ids": cids, "training_examples": [train[c] for c in cids], "diagnostics": row["retrieval_diagnostics"],
                "rouge1": rouge.score(item["answer"], answer)["rouge1"].fmeasure, "answer_words": len(words(answer)),
                "source_only_words": len((output_terms - query_terms) & context_terms),
                "input_overlap": len(output_terms & query_terms) / max(1, len(output_terms)),
                "reference_in_input": len(ref_terms & query_terms) / max(1, len(ref_terms)),
                "input_entity_mention_fraction": sum(f" {x} " in norm_answer for x in target_values) / max(1, len(target_values)),
                "predicate_recall": len(predicates & query_predicates) / max(1, len(query_predicates)),
                "global_words": len(words(body.get("Global Background", ""))),
                "logical_words": len(words(body.get("Logical Relations and Abstracts", ""))),
                "factual_words": len(words(body.get("Factual Evidence", context if optimized else ""))),
            }
        entry["shared_chunk_ids"] = sorted(set(entry["ours"]["chunk_ids"]) & set(entry["baseline"]["chunk_ids"]))
        result.append(entry)
    assert len(result) == 100
    stage = "corrected" if optimized else "original"
    write(OUTPUT / f"{dataset}_{stage}_paired.json", result)
    report = summarize(result, "ours")
    write(OUTPUT / f"{dataset}_{stage}_audit.json", report)
    return report


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    for dataset in BASELINES:
        print(dataset, json.dumps(audit(dataset)), flush=True)
