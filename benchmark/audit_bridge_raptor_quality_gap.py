"""Read-only comparison of answer scores and AALCR evidence coverage."""
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
STUDY = ROOT / "work/same_api_100"
OUT = PROJECT / "outputs/bridge-raptor-quality-audit"
sys.path[:0] = [str(ROOT), str(STUDY / "deps")]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

from benchmark.run_shared_token_experiment import evidence, read, write
from benchmark.verify_exact_bridge_recovery import configure
from benchmark.same_api_common import Corpus, PromptBuilder
from rag_base.exact_bridge_recovery import ExactBridgeRecovery


def words(value):
    text = unicodedata.normalize("NFKC", str(value)).casefold().replace(r"\n", " ")
    return re.findall(r"[^\W_]+", text)


def normalized(value):
    return " " + " ".join(words(value)) + " "


def answer_in(reference, contents):
    needle = normalized(reference)
    return len(needle) > 2 and any(needle in candidate for candidate in contents)


def evidence_text(prompt):
    # Exclude answer instructions, scope labels, citation headers and question.
    context = prompt.split("\n\n", 1)[1].rsplit("\n\n[Question]\n", 1)[0]
    clean = re.sub(r"(?m)^\[(?:Chunk ID|Abstract ID):[^\n]*\]\n", "", context)
    return re.sub(r"(?m)^\[(?:Global Background|Logical Relations and Abstracts|Factual Evidence|Retrieved Evidence)\]\n", "", clean)


def refusal(value):
    return bool(re.search(
        r"\binsufficient information\b|\bnot enough information\b|\bcannot (?:be )?(?:determine|determined|answer|answered)\b|"
        r"\b(?:not stated|not specified|not provided)\b|\b(?:information|evidence) (?:is )?(?:unavailable|insufficient)\b",
        value, flags=re.I,
    ))


def main():
    def offline(event, _):
        if event == "socket.connect":
            raise RuntimeError("Network not used for the audit")
    sys.addaudithook(offline)
    import torch
    from threadpoolctl import threadpool_limits
    from rouge_score import rouge_scorer
    from benchmark.evaluate_all_methods import extract_answer_from_text
    from rag_base import bridge_retrieval as br
    from rag_base.bridge_enhancements import BridgeConfig
    from trag_tree.hash import cuckoo_lookup_pair_ids

    cfg = configure()
    torch.set_num_threads(1)
    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    previous = read(PROJECT / "outputs/bridge-exact-recovery/full_report.json")
    saved = ROOT / "work/raptor_collapsed_2000/full"
    datasets = {}
    for name in ("aalcr", "medqa"):
        exact = next(row for row in previous["datasets"] if row["dataset"] == name and row["variant"] == "exact")
        bridge = read(exact["prediction_file"])
        raptor = read(saved / f"{name}_predictions.json")
        assert len(bridge) == len(raptor) == 100
        rows = []
        for old, new in zip(bridge, raptor):
            assert old["question"] == new["question"] and old["expected_answer"] == new["expected_answer"]
            ref = new["expected_answer"]
            scores = {}
            for method, row in (("bridge", old), ("raptor", new)):
                answer = extract_answer_from_text(row["answer"])
                scores[method] = {"r1": scorer.score(ref, answer)["rouge1"].fmeasure, "refusal": refusal(answer),
                                  "answer": answer, "tokens": row["context_tokens"]}
            rows.append({"question": new["question"], "expected": ref, **scores})
        datasets[name] = {
            "rows": rows,
            "means": {method: {key: statistics.mean(row[method][key] for row in rows)
                               for key in ("r1", "refusal", "tokens")} for method in ("bridge", "raptor")},
            "paired": {
                "raptor_higher_r1": sum(row["raptor"]["r1"] > row["bridge"]["r1"] for row in rows),
                "bridge_higher_r1": sum(row["bridge"]["r1"] > row["raptor"]["r1"] for row in rows),
                "bridge_only_refusal": sum(row["bridge"]["refusal"] and not row["raptor"]["refusal"] for row in rows),
                "raptor_only_refusal": sum(row["raptor"]["refusal"] and not row["bridge"]["refusal"] for row in rows),
            },
        }

    # Reconstruct the exact Bridge Prompt, then change only the number of
    # factual chunks in a retrieval-only diagnostic from the same pool.
    name = "aalcr"
    baseline = next(row for row in previous["datasets"] if row["dataset"] == name and row["variant"] == "exact")
    old = read(baseline["prediction_file"])
    raptor = read(saved / "aalcr_prepared.json")
    examples = read(STUDY / "full_aalcr_100_manifest.json")
    source = next(row for row in cfg["datasets"] if row["dataset"] == name)
    corpus = Corpus(name)
    corpus.warm_dense()
    normalized_chunks = [normalized(text) for text in corpus.chunks]
    builder = PromptBuilder()
    budgeted_builder = PromptBuilder(max_context_tokens=2000)
    config = BridgeConfig.from_env()
    report = datasets[name]["rows"]
    with threadpool_limits(limits=1):
        engine = ExactBridgeRecovery(ROOT, name, ROOT / Path(source["context_index"]).parent, batch_size=2)
        try:
            for i, (item, record, rapid) in enumerate(zip(examples, old, raptor)):
                question = item.get("prompt", item.get("question"))
                assert question == record["question"] == rapid["question"]
                scope = f"{item['document_category']}/{item['document_set_id']}"
                vector = engine.encode_query(question)
                retrieval = br.retrieve_bridge_context(
                    query=question, query_embedding=vector, query_embedding_normalized=True,
                    db=engine.adapter.db, table_name=engine.adapter.table, forest=engine.adapter.forest,
                    nlp=engine.adapter.nlp, embed_model=engine.model, k=8, subfolder_path=scope, context_batch_size=2,
                )
                base = evidence(replace(retrieval, chunks=retrieval.chunks[:3]))
                base_prompt, base_tokens = builder.build(question, base)
                wider_prompt, wider_tokens = builder.build(question, evidence(retrieval))
                matches = hashlib.sha256(base_prompt.encode()).hexdigest() == record["prompt_sha256"]
                assert hashlib.sha256(rapid["prompt"].encode()).hexdigest() == rapid["prompt_sha256"]
                ref = record["expected_answer"]
                diag = br.get_query_diagnostics()
                cache = br.get_bridge_record_cache(engine.adapter.db, engine.adapter.table)
                by_id, _ = br._forest_node_maps(engine.adapter.forest, scope)
                raw_ids = {int(pair) for entity in diag["entities"] for pair in cuckoo_lookup_pair_ids(entity)}
                def covered_chunks(pairs):
                    return {int(chunk) for pair in pairs if pair in by_id for chunk in by_id[pair].get_chunk_ids()}

                candidates, _ = br._bounded_fact_ids(
                    [by_id[key] for key in diag["factual_abstract_ids"]], vector, cache, engine.model, config.max_candidate_chunks,
                )
                pool = {key for key in candidates if key in cache.chunks and br._path_matches(
                    cache.chunks[key].get("subfolder_path", ""), scope,
                )}
                assert len(pool) == diag["candidate_chunk_count"]
                factual_ids = {int(chunk["chunk_id"]) for chunk in retrieval.chunks[:3]}
                extra = [(cid, similarity) for cid, similarity in corpus.dense_ids(vector, scope, k=8)
                         if cid not in factual_ids][:5]
                supplemental = corpus.raw_evidence(extra).sections["Factual Evidence"]
                base.sections["Factual Evidence"].extend(supplemental)
                hybrid_prompt, _ = builder.build(question, base)
                base.sections = {"Factual Evidence": base.sections["Factual Evidence"],
                                 **{label: blocks for label, blocks in base.sections.items() if label != "Factual Evidence"}}
                hybrid_budgeted_prompt, _ = budgeted_builder.build(question, base)
                raptor_raw = []
                for hit in rapid["retrieved_sources"]:
                    if "chunk_id" not in hit:
                        continue
                    raw = corpus.chunks[hit["chunk_id"]]
                    if "source_span" in hit:
                        start, end = hit["source_span"]
                        raw = raw[start:end]
                    raptor_raw.append(normalized(raw))
                base_raw = [normalized(chunk["content"]) for chunk in retrieval.chunks[:3]]
                report[i]["evidence"] = {
                    "bridge_prompt_matches": matches,
                    "bridge_prompt_hit": answer_in(ref, [normalized(evidence_text(base_prompt))]),
                    "bridge_raw_hit": answer_in(ref, base_raw),
                    "bridge_candidate_hit": answer_in(ref, [normalized_chunks[key] for key in pool]),
                    "cuckoo_raw_anchor_hit": answer_in(ref, [normalized_chunks[key] for key in covered_chunks(raw_ids)]),
                    "bridge_seed_anchor_hit": answer_in(ref, [normalized_chunks[key] for key in covered_chunks(diag["initial_abstract_ids"])]),
                    "bridge_raw_top8_hit": answer_in(ref, [normalized(chunk["content"]) for chunk in retrieval.chunks]),
                    "bridge_prompt_top8_hit": answer_in(ref, [normalized(evidence_text(wider_prompt))]),
                    "hybrid_prompt_hit": answer_in(ref, [normalized(evidence_text(hybrid_prompt))]),
                    "hybrid_facts_first_2000_hit": answer_in(ref, [normalized(evidence_text(hybrid_budgeted_prompt))]),
                    "dense_supplement_raw_hit": answer_in(ref, [normalized_chunks[key] for key, _ in extra]),
                    "raptor_prompt_hit": answer_in(ref, [normalized(evidence_text(rapid["prompt"]))]),
                    "raptor_raw_hit": answer_in(ref, raptor_raw),
                    "scope_hit": answer_in(ref, [normalized_chunks[key] for key in corpus.scopes[scope]]),
                    "bridge_candidates": len(pool), "bridge_prompt_tokens": base_tokens, "bridge_top8_tokens": wider_tokens,
                    "bridge_raw_chunk_ids": [chunk["chunk_id"] for chunk in retrieval.chunks[:3]],
                    "raptor_raw_chunk_ids": [hit["chunk_id"] for hit in rapid["retrieved_sources"] if "chunk_id" in hit],
                    "bridge_fallback": diag["used_fallback"],
                    "bridge_actual_depth": [diag["actual_up_depth"], diag["actual_down_depth"]],
                    "possible_reference_tokens": len(words(ref)),
                }
        finally:
            engine.close()

    matched = [row for row in report if row["evidence"]["bridge_prompt_matches"]]
    flags = [key for key, value in matched[0]["evidence"].items() if isinstance(value, bool)]
    datasets[name]["coverage"] = {
        "samples": len(matched),
        "counts": {key: sum(row["evidence"][key] for row in matched) for key in flags},
        "raptor_only_prompt_hit": sum(row["evidence"]["raptor_prompt_hit"] and not row["evidence"]["bridge_prompt_hit"]
                                     for row in matched),
        "bridge_only_prompt_hit": sum(row["evidence"]["bridge_prompt_hit"] and not row["evidence"]["raptor_prompt_hit"]
                                     for row in matched),
        "lost_before_bridge_candidate_pool": sum(row["evidence"]["scope_hit"] and not row["evidence"]["bridge_candidate_hit"]
                                                 for row in matched),
        "lost_after_bridge_candidate_pool": sum(row["evidence"]["bridge_candidate_hit"] and not row["evidence"]["bridge_raw_hit"]
                                                for row in matched),
        "pool_miss_without_raw_anchor_hit": sum(row["evidence"]["scope_hit"] and not row["evidence"]["bridge_candidate_hit"]
                                                and not row["evidence"]["cuckoo_raw_anchor_hit"] for row in matched),
        "raw_top8_additional_hits": sum(row["evidence"]["bridge_raw_top8_hit"] and not row["evidence"]["bridge_raw_hit"]
                                       for row in matched),
        "hybrid_additional_prompt_hits": sum(row["evidence"]["hybrid_prompt_hit"] and not row["evidence"]["bridge_prompt_hit"]
                                              for row in matched),
        "hybrid_recovered_pool_misses": sum(row["evidence"]["dense_supplement_raw_hit"] and not row["evidence"]["bridge_candidate_hit"]
                                             for row in matched),
        "actual_depth": dict(Counter(str(row["evidence"]["bridge_actual_depth"]) for row in matched)),
    }
    write(OUT / "quality_gap_audit.json", {
        "datasets": datasets, "api_calls": 0,
        "limitations": "Historical answer runs used the same model and fixed questions but run separately. Evidence hit is contiguous normalized reference-string occurrence and does not measure entailment. Top 8 and scoped dense supplementation are retrieval-only diagnostics; no answer metrics were computed for them.",
    })
    for name, data in datasets.items():
        print(json.dumps({"dataset": name, **{k: v for k, v in data.items() if k != "rows"}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
