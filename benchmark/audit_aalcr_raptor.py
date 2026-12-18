"""Read-only pairing of AALCR's published Bridge and RAPTOR answers."""

import argparse
import os
from pathlib import Path
import re
import statistics
import sys
from unicodedata import normalize
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "work/same_api_100/deps")]
os.chdir(ROOT)
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

from benchmark.run_zip_entity_study import question, scope_of
from benchmark.same_api_common import PromptBuilder, aalcr_source_files, read_json, sha, write_json
from benchmark.verify_exact_bridge_recovery import configure


PROJECT = ROOT.parents[2]
OUTPUT = PROJECT / "outputs/bridge-aalcr-raptor-quality-audit"
HISTORICAL = PROJECT / "outputs/bridge-aalcr-graph-evidence-fix"
RAPTOR = ROOT / "work/raptor_collapsed_2000/full"
PANEL = ROOT / "work/same_api_100/full_aalcr_100_manifest.json"
HEADINGS = re.compile(r"(?m)^\[(Global Background|Logical Relations and Abstracts|Factual Evidence|Retrieved Evidence)\]\n")
INSUFFICIENT = re.compile(r"\b(?:insufficient|not enough|cannot (?:determine|answer)|(?:do|does) not (?:provide|contain|specify|identify))\b", re.I)
SOURCE_LABEL = re.compile(r"(?m)^\[(?:(?:Chunk|Abstract) ID:|(?:C\d+|A-?\d+) \| )[^\n]+\n")
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?![\w.])")


def bridge_engine():
    from rag_base.exact_bridge_recovery import ExactBridgeRecovery

    config = configure()
    source = next(row for row in config["datasets"] if row["dataset"] == "aalcr")
    return ExactBridgeRecovery(ROOT, "aalcr", ROOT / Path(source["context_index"]).parent, batch_size=2)


def terms(text, scorer):
    return set(scorer._tokenizer.tokenize(text))


def fraction(expected, source):
    return len(expected & source) / len(expected) if expected else None


def evidence_sections(prompt, text):
    target = "\n\n[Question]\n" + text
    assert prompt.endswith(target)
    sections = HEADINGS.split(prompt[:-len(target)])
    return {key: SOURCE_LABEL.sub("", body.strip()) for key, body in zip(sections[1::2], sections[2::2])}


def compare(panel, rows_by_method, *, prepared_by_method):
    from rouge_score.rouge_scorer import RougeScorer
    from benchmark.evaluate_all_methods import extract_answer_from_text

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    comparisons = []
    for i, item in enumerate(panel):
        query = question(item)
        reference = item["answer"]
        reference = " ".join(map(str, reference)) if isinstance(reference, list) else reference
        key_terms = {w for w in terms(reference, scorer) - terms(query, scorer) if len(w) >= 3}
        key_numbers = set(NUMBER.findall(reference)) - set(NUMBER.findall(query))
        allowed = aalcr_source_files(item)
        entry = {"index": i, "question_id": item["question_id"], "scope": scope_of(item, "aalcr"),
                 "question": query, "reference": reference, "source_allowlist": sorted(allowed or ()),
                 "novel_reference_terms": sorted(key_terms), "novel_reference_numbers": sorted(key_numbers)}
        for method, saved in rows_by_method.items():
            row, prepared = saved[i], prepared_by_method[method][i]
            assert row["question"] == query and row["expected_answer"] == item["answer"]
            assert row.get("response_model", row.get("model")) == "deepseek-v4.1-flash"
            prompt = prepared["prompt"]
            assert sha(prompt) == row["prompt_sha256"] == prepared["prompt_sha256"]
            sections = evidence_sections(prompt, query) if prompt.endswith("\n\n[Question]\n" + query) else prepared["evidence_text"]
            evidence = "\n".join(sections.values())
            answer = extract_answer_from_text(row["answer"])
            sources = row["retrieved_sources"]
            files = {normalize("NFC", s["source_file"]) for s in sources}
            entry[method] = {
                "rouge1": scorer.score(reference, answer)["rouge1"].fmeasure, "answer": answer, "raw_answer": row["answer"],
                "prompt": prompt, "prompt_sha256": row["prompt_sha256"], "sections": sections, "sources": sources,
                "source_files": sorted(files), "outside_allowlist": sorted(files - allowed) if allowed else [],
                "context_tokens": row["context_tokens"],
                "novel_term_coverage": fraction(key_terms, terms(evidence, scorer)),
                "novel_number_coverage": fraction(key_numbers, set(NUMBER.findall(evidence))),
                "abstention_match": bool(INSUFFICIENT.search(answer)),
                "diagnostics": row["retrieval_diagnostics"],
            }
        comparisons.append(entry)
    return comparisons


def stats(comparisons):
    result = {"count": len(comparisons)}
    for method in ("bridge", "raptor", "updated"):
        if method not in comparisons[0]:
            continue
        rows = [item[method] for item in comparisons]
        means = {}
        for key in ("rouge1", "novel_term_coverage", "novel_number_coverage", "context_tokens"):
            values = [r[key] for r in rows if r[key] is not None]
            means[key] = statistics.mean(values)
            means[key + "_samples"] = len(values)
        result[method] = means | {
            "abstention_matches": sum(r["abstention_match"] for r in rows),
            "mean_sources": statistics.mean(len(r["sources"]) for r in rows),
            "mean_files": statistics.mean(len(r["source_files"]) for r in rows),
            "outside_allowlist": [item["index"] for item in comparisons if item[method]["outside_allowlist"]],
        }
    return result


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(1)
    panel = read_json(PANEL)
    old = read_json(HISTORICAL / "aalcr_bridge_adaptive_predictions.json")
    raptor = read_json(RAPTOR / "aalcr_predictions.json")
    raptor_prepared = read_json(RAPTOR / "aalcr_prepared.json")
    assert len(panel) == len(old) == len(raptor) == len(raptor_prepared) == 100
    prepared = []
    with threadpool_limits(1):
        engine = bridge_engine()
        builder = PromptBuilder()
        warnings.filterwarnings("ignore", message=r"\[W036\].*")
        try:
            for i, (item, scored) in enumerate(zip(panel, old, strict=True)):
                text, scope = question(item), scope_of(item, "aalcr")
                vector = engine.encode_query(text)
                files = aalcr_source_files(item)
                mode = "allowlist"
                evidence = engine.retrieve(text, vector, scope, source_files=files)
                prompt, tokens = builder.build(text, evidence)
                if sha(prompt) != scored["prompt_sha256"] and scored["answer_reused"]:
                    mode = "document_set"
                    evidence = engine.retrieve(text, vector, scope)
                    prompt, tokens = builder.build(text, evidence)
                assert sha(prompt) == scored["prompt_sha256"] and tokens == scored["context_tokens"], i
                assert evidence.sources == scored["retrieved_sources"], i
                prepared.append({"prompt": prompt, "prompt_sha256": sha(prompt), "replay_scope": mode})
        finally:
            engine.close()
    compare_rows = compare(panel, {"bridge": old, "raptor": raptor},
                           prepared_by_method={"bridge": prepared, "raptor": raptor_prepared})
    summary = stats(compare_rows)
    assert abs(summary["bridge"]["rouge1"] - 0.2323) < .00005
    assert abs(summary["raptor"]["rouge1"] - 0.3835) < .00005
    write_json(OUTPUT / "historical_paired.json", compare_rows)
    write_json(OUTPUT / "historical_audit.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
