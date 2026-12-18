"""Verify the published benchmark prompts and replay corrected context packing offline."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.same_api_common import BudgetedPromptBuilder, Evidence, PromptBuilder, read_json, sha, write_json


OUT = ROOT.parents[2] / "outputs"
WORK = ROOT / "work"
DATASETS = ("aalcr", "medqa", "aeslc", "dart")
QUALITY_METHODS = ("naive", "raptor", "tree", "graph", "bridge")
FACTUAL = "Factual Evidence"
QUESTION = "\n\n[Question]\n"
SECTIONS = re.compile(r"(?:\A|\n\n)\[(Global Background|Logical Relations and Abstracts|Factual Evidence)\]\n")


def load_rows(path, *, method=None):
    data = read_json(path)
    rows = data if isinstance(data, list) else data["rows"]
    rows = sorted((row for row in rows if method is None or row["method"] == method),
                  key=lambda row: row.get("question_index", 0))
    if len(rows) != 100:
        raise ValueError(f"Expected 100 original questions in {path}")
    return rows


def assets(dataset, method):
    if dataset in ("aeslc", "dart"):
        run = WORK / "generation_benchmarks_100" / dataset
        if method == "tree":
            selected = OUT / "bridge-tree-unlimited-roots" / dataset
            return selected / "prepared.json", selected / "predictions.json", None
        if method == "bridge":
            selected = OUT / "bridge-generation-quality-audit/bridge-native-generation-v1" / dataset
            return selected / "prepared.json", selected / "predictions.json", None
        label = "graph_entity" if method == "graph" else method
        return run / "prepared.json", run / f"{label}_predictions.json", label
    if method == "naive":
        file = ROOT / "benchmark/results/same_api_100" / f"{dataset}_naive_100_same-api-100-v1.json"
        return file, file, None
    if method == "raptor":
        run = WORK / "raptor_collapsed_2000/full"
        return run / f"{dataset}_prepared.json", run / f"{dataset}_predictions.json", None
    if method == "tree":
        run = OUT / "bridge-tree-factual-reserve" / dataset
        return run / "prepared.json", run / "predictions.json", None
    if method == "graph" and dataset == "medqa":
        run = WORK / "zip_entity_fifo_study/full"
        return run / "medqa_prepared.json", run / "medqa_graph_entity_predictions.json", "graph_entity"
    if method == "graph":
        run = OUT / "bridge-aalcr-graph-evidence-fix"
        return run / "prepared.json", run / "aalcr_graph_entity_predictions.json", None
    if dataset == "medqa":
        file = OUT / "bridge-exact-recovery/medqa_full_4053fec8c4_answers_exact.json"
        return file, file, None
    run = OUT / "bridge-aalcr-raptor-quality-audit/bridge-long-document-v2"
    return run / "prepared.json", run / "predictions.json", None


def source_block(source, chunks):
    return (f"[Chunk ID: C{source['chunk_id']} | source ID: {source['source_id']} | "
            f"file: {source['source_file']}]\n{chunks[int(source['chunk_id'])]}")


def split_prompt(prompt, question):
    tail = QUESTION + question
    if not prompt.endswith(tail):
        raise ValueError("Prompt changed or clipped the question")
    return prompt[:-len(tail)].split("\n\n", 1)


def replay(dataset, method, saved, question, chunks, legacy, fixed, medqa_evidence):
    prompt = saved.get("prompt")
    if dataset == "medqa" and method == "bridge":
        entry = medqa_evidence
        evidence = Evidence(**entry.get("historical_evidence", entry["evidence"]))
        prompt, _ = legacy.build(question, evidence)
    if prompt is None:
        evidence = Evidence()
        evidence.sections[FACTUAL] = [source_block(s, chunks) for s in saved["retrieved_sources"]]
        prompt, _ = legacy.build(question, evidence)
    assert sha(prompt) == saved["prompt_sha256"]
    token_count = lambda text: len(fixed.encoding.encode(text, disallowed_special=()))

    if method == "bridge" and dataset in ("aeslc", "dart"):
        demonstrations, _, target = prompt.rpartition("\n\nTARGET INPUT\n")
        assert target.rpartition("\n\nReturn the final output")[0] == question
        demonstration_text = demonstrations.split("\n\n[Example", 1)[1]
        example_tokens = token_count(("[Example" + demonstration_text).rstrip())
        assert example_tokens <= 950
        return prompt, prompt, {"format": "training demonstrations", "context_tokens_before": example_tokens,
                                "context_tokens_after": example_tokens, "limit": 950}

    prefix, context = split_prompt(prompt, question)
    if method == "raptor" or (method == "bridge" and dataset == "aalcr"):
        assert context.startswith("[Retrieved Evidence]\n")
        body = context.removeprefix("[Retrieved Evidence]\n")
        length = token_count(body)
        limit = 2000 if method == "raptor" else 2800
        assert body and body != "(none)" and 0 < length <= limit and saved["context_tokens"] == length
        if method == "bridge":
            for source in (s for s in saved["retrieved_sources"] if "chunk_id" in s):
                chunk = int(source["chunk_id"])
                filename = source["source_file"].rsplit("/", 1)[-1]
                assert f"[C{chunk} | {filename}]\n{chunks[chunk]}" in body
        return prompt, prompt, {"format": "retrieved evidence", "context_tokens_before": length,
                                "context_tokens_after": length, "limit": limit}

    parts = SECTIONS.split(context)
    assert len(parts) == 7 and not parts[0]
    sections = dict(zip(parts[1::2], parts[2::2], strict=True))
    before_facts = sections[FACTUAL]
    raw = evidence.sections[FACTUAL] if dataset == "medqa" and method == "bridge" else [
        source_block(s, chunks) for s in saved["retrieved_sources"] if "chunk_id" in s
    ]
    assert raw
    before_tokens = token_count(context)
    before_count = sum(block in before_facts for block in raw)
    if before_tokens <= fixed.max_context_tokens and before_count == len(raw):
        return prompt, prompt, {"format": "layered evidence", "context_tokens_before": before_tokens,
                                "context_tokens_after": before_tokens, "limit": fixed.max_context_tokens,
                                "raw_expected": len(raw), "full_raw_before": before_count, "full_raw_after": before_count}
    if (dataset, method) != ("medqa", "bridge"):
        # Archived text supplies the admitted summary prefix. A stricter budget
        # can only shorten that prefix when restoring the original passages.
        evidence = Evidence(sections={
            name: (raw if name == FACTUAL else [] if section == "(none)" else section.split("\n---\n"))
            for name, section in sections.items()
        })
    updated, used = fixed.build(question, evidence)
    _, packed = split_prompt(updated, question)
    after_facts = SECTIONS.split(packed)[-1]
    after_count = sum(block in after_facts for block in raw)
    assert token_count(packed) == used <= fixed.max_context_tokens and after_count == len(raw)
    return prompt, prefix + "\n\n" + packed + QUESTION + question, {
        "format": "layered evidence", "context_tokens_before": before_tokens, "context_tokens_after": used,
        "limit": fixed.max_context_tokens, "raw_expected": len(raw), "full_raw_before": before_count,
        "full_raw_after": after_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medqa-evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from rag_base.build_index import collect_chunks

    frozen_medqa = read_json(args.medqa_evidence or args.output / "medqa_original_evidence.json")
    legacy, fixed = PromptBuilder(), BudgetedPromptBuilder()
    report, retest = {}, []
    for dataset in DATASETS:
        if dataset in ("aeslc", "dart"):
            folder = WORK / "generation_benchmarks_100" / dataset
            panel = read_json(folder / "test_panel.json")
            chunks = [f"Training input:\n{row['input']}\nTraining reference:\n{row['answer']}"
                      for row in read_json(folder / "train_examples.json")]
        else:
            panel = read_json(WORK / "same_api_100" / f"full_{dataset}_100_manifest.json")
            source = "lcr_chunks.txt" if dataset == "aalcr" else "medqa_textbook/medqa_chunks.txt"
            chunks = collect_chunks(str(ROOT / "extracted_data" / source))
        report[dataset] = {}
        for method in QUALITY_METHODS:
            prepared, predictions, filter_method = assets(dataset, method)
            old = load_rows(prepared, method=filter_method)
            answers = load_rows(predictions)
            rows = []
            for i, (saved, answer, item) in enumerate(zip(old, answers, panel, strict=True)):
                question = item.get("prompt", item.get("question", item.get("input")))
                assert saved["question"] == answer["question"] == question
                assert saved["prompt_sha256"] == answer["prompt_sha256"]
                assert answer.get("response_model", answer["model"]) == "deepseek-v4.1-flash"
                before, after, details = replay(dataset, method, saved, question, chunks, legacy, fixed, frozen_medqa[i])
                usage = answer.get("usage") or {}
                max_tokens = answer.get("max_tokens", answer.get("generation_max_tokens"))
                near_cap = max_tokens is not None and usage.get("completion_tokens", 0) >= max_tokens
                record = {"question_index": i, "before_sha256": sha(before), "after_sha256": sha(after),
                          "completion_reached_requested_limit": near_cap, "finish_reason": answer.get("finish_reason"),
                          **details}
                rows.append(record)
                if before != after:
                    retest.append(record | {"dataset": dataset, "method": method, "prompt": after,
                                            "task_id": f"window-verified:{dataset}:{method}:{i}",
                                            "prompt_sha256": sha(after)})
            result = {"samples": len(rows), "prompts_changed": sum(r["before_sha256"] != r["after_sha256"] for r in rows),
                      "raw_incomplete_before": sum(r.get("full_raw_before", 0) < r.get("raw_expected", 0) for r in rows),
                      "no_raw_before": sum(r.get("raw_expected", 0) > 0 and r["full_raw_before"] == 0 for r in rows),
                      "over_budget_before": sum(r["context_tokens_before"] > r["limit"] for r in rows),
                      "answer_completion_reached_requested_limit": sum(r["completion_reached_requested_limit"] for r in rows),
                      "answer_finish_reasons": dict(Counter(r["finish_reason"] or "not stored" for r in rows)),
                      "prediction_file": str(predictions), "questions": rows}
            report[dataset][method] = result
            print(dataset, method, {key: value for key, value in result.items()
                                    if key not in ("questions", "prediction_file")}, flush=True)
    write_json(args.output / "context_window_audit.json", report)
    write_json(args.output / "changed_prompts.json", retest)


if __name__ == "__main__":
    main()
