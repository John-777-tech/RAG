"""Compare adaptive selection with the fixed 12-passage Bridge control."""

import argparse
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
from statistics import mean
import sys
import time
from urllib.parse import urlsplit
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from benchmark.generation_benchmark_data import digest
from benchmark.run_bridge_coverage import (
    CONFIG, CONTRACT, DATASETS, GENERATION, MODEL, OUTPUT as PREVIOUS, OUTPUTS, QA,
    code_files, panel_path, protected_files, subject, verify_files,
)
from benchmark.run_generation_benchmarks import GenerationCorpus
from benchmark.run_zip_entity_study import QUALITY, generate
from benchmark.same_api_common import Corpus, SharedAPI, aalcr_source_files, read_json, sha, write_json
from benchmark.verify_exact_bridge_recovery import configure
from rag_base.bridge_coverage import CoverageBridge, select_passages
from rag_base.exact_bridge_recovery import ExactBridgeRecovery


OUTPUT = OUTPUTS / "bridge-coverage-adaptive-v2"
ARMS = ("fixed", "adaptive")
MIN_GAIN = 0.01


def protected():
    files = [PREVIOUS / name for name in ("report.json", "paired_diagnostics.json", "answer_checkpoint.json")]
    for dataset in DATASETS:
        files.extend(PREVIOUS / dataset / name for name in ("prepared.json", "predictions.json"))
    return protected_files() | {str(path): digest(path) for path in files}


def code_identity():
    files = code_files()
    files[str(Path(__file__))] = digest(Path(__file__))
    return files


def prepare(dataset, frozen, implementation, settings, *, output=OUTPUT, expansion=None,
            repair=None, frozen_panel=None, ranker=None, fact_span=None, sample_indexes=None):
    import tiktoken
    from unicodedata import normalize

    panel = read_json(panel_path(dataset))
    if repair is not None:
        from rag_base.bridge_evidence_repair import repair_evidence

        assert expansion is None and len(frozen_panel) == len(panel)
    if ranker is not None:
        from rag_base.bridge_direct_evidence import repair_direct_evidence

        assert repair is not None
    if fact_span is not None:
        from rag_base.bridge_fact_spans import repair_fact_spans

        assert repair is not None and ranker is None
    controls = ("adaptive",) if repair is not None else ARMS
    archived = read_json(PREVIOUS / dataset / "prepared.json")
    assert archived["panel_sha256"] == digest(panel_path(dataset))
    assert archived["selection_config"] == asdict(CONFIG)
    assert archived["bridge_config"] == settings and len(panel) == len(archived["rows"]) == 100
    corpus = GenerationCorpus(dataset) if dataset in GENERATION else Corpus(dataset)
    if dataset in GENERATION:
        corpus.load_vectors()
    corpus.warm_dense()
    engine = ExactBridgeRecovery(ROOT, dataset, corpus.v4_work, batch_size=2,
                                 entities_file=getattr(corpus, "entities_file", None))
    encoding = tiktoken.get_encoding("cl100k_base")
    method = CoverageBridge(corpus, engine, encoding, CONFIG)

    def measure(i):
        item = panel[i]
        query = subject(item, dataset)
        if dataset == "aalcr":
            scope = f"{item['document_category']}/{item['document_set_id']}"
            allowed = aalcr_source_files(item)
        else:
            scope, allowed = "", None
        prior = archived["rows"][i]
        assert query == prior["question"] and item["answer"] == prior["expected_answer"]
        start = time.perf_counter()
        query_encoding = method.encode(query)
        encoded = time.perf_counter()
        choices = method.score_candidates(query, query_encoding, scope, allowed)
        candidate_replayed = False
        if frozen_panel is not None:
            reference = frozen_panel[i]
            assert query == reference["question"] and item["answer"] == reference["expected_answer"]
            known_ids = reference["candidate_ids"]
            if choices.ids != known_ids:
                choices = method.score_candidate_ids(
                    query_encoding, known_ids, choices.bridge_ids.intersection(known_ids), choices.bridge_fallback,
                )
                candidate_replayed = True
            assert choices.ids == known_ids
        candidates_ready = time.perf_counter()
        # Both arms receive this exact candidate set and scoring arrays.
        arms = {}
        order = controls if i % 2 == 0 else controls[::-1]
        for arm in order:
            begin = time.perf_counter()
            policy = choices.adaptive(CONFIG.lexical_weight, MIN_GAIN) if arm == "adaptive" else None
            selected, context, tokens = select_passages(
                choices.blocks, choices.vectors, choices.relevance, choices.support,
                encoding, CONFIG, adaptive=policy,
            )
            chosen = time.perf_counter()
            prefix = GENERATION.get(dataset, QA)
            prompt = prefix + "\n\n" + context + "\n\n[Target]\n" + query + CONTRACT
            assembled = time.perf_counter()
            rows = [choices.ids[pos] for pos in selected]
            assert tokens == len(encoding.encode(context, disallowed_special=())) <= CONFIG.max_context_tokens
            if allowed and any(normalize("NFC", corpus.metadata[cid]["source_file"]) not in allowed for cid in rows):
                raise RuntimeError("An elected passage escaped the source allowlist")
            arms[arm] = {"prompt": prompt, "prompt_sha256": sha(prompt), "sources": rows,
                         "context_tokens": tokens, "select_s": chosen - begin,
                         "complete_s": candidates_ready - start + assembled - begin,
                         "selected_positions": selected}
            if arm == "adaptive":
                adaptive_selection = selected, context, tokens
        pools = dict.fromkeys(controls, choices)
        if repair is not None:
            begin = time.perf_counter()
            if fact_span is not None:
                source_paths = [corpus.metadata[cid]["source_file"] for cid in choices.ids]
                result, diagnostics = repair_fact_spans(
                    query, query_encoding[1], choices, adaptive_selection, encoding, CONFIG.max_context_tokens,
                    fact_span, source_paths,
                )
            elif ranker is None:
                result, diagnostics = repair_evidence(
                    choices, adaptive_selection, encoding, CONFIG.max_context_tokens, repair,
                )
            else:
                result, diagnostics = repair_direct_evidence(
                    query, query_encoding[1], choices, adaptive_selection, encoding, CONFIG.max_context_tokens,
                    repair, ranker,
                )
            selected, context, tokens = result
            selected_at = time.perf_counter()
            prompt = GENERATION.get(dataset, QA) + "\n\n" + context + "\n\n[Target]\n" + query + CONTRACT
            assembled = time.perf_counter()
            sources = [choices.ids[pos] for pos in selected]
            assert tokens == len(encoding.encode(context, disallowed_special=())) <= CONFIG.max_context_tokens
            if allowed and any(normalize("NFC", corpus.metadata[cid]["source_file"]) not in allowed for cid in sources):
                raise RuntimeError("Repaired evidence escaped the source allowlist")
            repair_s = selected_at - begin
            arms["repaired"] = {"prompt": prompt, "prompt_sha256": sha(prompt), "sources": sources,
                                "context_tokens": tokens, "repair_s": repair_s,
                                "select_s": arms["adaptive"]["select_s"] + repair_s,
                                "complete_s": (candidates_ready - start + arms["adaptive"]["select_s"]
                                               + assembled - begin),
                                "selected_positions": selected, **diagnostics}
            pools["repaired"] = choices
        if expansion is not None:
            from rag_base.bridge_expansion import expand_once

            begin = time.perf_counter()
            expanded, result, diagnostics = expand_once(
                method, query_encoding, scope, allowed, choices, adaptive_selection, expansion,
            )
            selected_at = time.perf_counter()
            selected, context, tokens = result
            prompt = GENERATION.get(dataset, QA) + "\n\n" + context + "\n\n[Target]\n" + query + CONTRACT
            assembled = time.perf_counter()
            sources = [expanded.ids[pos] for pos in selected]
            assert tokens == len(encoding.encode(context, disallowed_special=())) <= CONFIG.max_context_tokens
            if allowed and any(normalize("NFC", corpus.metadata[cid]["source_file"]) not in allowed for cid in sources):
                raise RuntimeError("Supplemental evidence escaped the source allowlist")
            arms["expanded"] = {"prompt": prompt, "prompt_sha256": sha(prompt), "sources": sources,
                                "context_tokens": tokens, "followup_s": selected_at - begin,
                                "select_s": arms["adaptive"]["select_s"] + selected_at - begin,
                                "complete_s": (candidates_ready - start + arms["adaptive"]["select_s"]
                                               + assembled - begin),
                                "selected_positions": selected, **diagnostics}
            pools["expanded"] = expanded
        for arm, data in arms.items():
            pool = pools[arm]
            coverage = pool.adaptive(CONFIG.lexical_weight, MIN_GAIN)
            selected = data.pop("selected_positions")
            arms[arm]["facet_support"] = float(pool.support[selected].max(axis=0).mean())
            arms[arm]["semantic_support"] = float(pool.semantic[selected].max(axis=0).mean())
            arms[arm]["query_term_coverage"] = float(np.dot(
                coverage.term_matches[selected].any(axis=0), coverage.term_weights,
            ))
            if fact_span is not None:
                from rag_base.bridge_coverage import terms
                from rag_base.bridge_fact_spans import SEPARATOR, visible

                context = data["prompt"].partition("[Retrieved Evidence]\n")[2].rpartition("\n\n[Target]\n")[0]
                words = terms(visible("\n".join(block.partition("\n")[2] for block in context.split(SEPARATOR))))
                arms[arm]["query_term_coverage"] = float(np.dot(
                    [word in words for word in sorted(pool.weights)], coverage.term_weights,
                ))
        return {"index": i, "question": query, "expected_answer": item["answer"],
                "previous_prompt_sha256": prior["prompt_sha256"],
                "candidate_ids": choices.ids, "encode_s": encoded - start,
                "candidate_s": candidates_ready - encoded,
                **({"candidate_replayed": candidate_replayed} if frozen_panel is not None else {}), **arms}

    indexes = range(len(panel)) if sample_indexes is None else sample_indexes
    try:
        smoke = {i: measure(i) for i in ([0, 49, 99] if sample_indexes is None else indexes)}
        rows = []
        for i in indexes:
            row = measure(i)
            if i in smoke:
                for arm in smoke[i].keys() & {"fixed", "adaptive", "expanded", "repaired"}:
                    assert row[arm]["prompt_sha256"] == smoke[i][arm]["prompt_sha256"]
            rows.append(row)
            if (i + 1) % 25 == 0:
                print(dataset, "paired retrieval", i + 1, flush=True)
    finally:
        engine.close()
    verify_files(frozen | implementation)
    if repair is not None:
        matches = sum(r["adaptive"]["prompt_sha256"] == frozen_panel[r["index"]]["adaptive"]["prompt_sha256"]
                      for r in rows)
        print(dataset, "adaptive archive matches", matches, "candidate pools replayed",
              sum(r["candidate_replayed"] for r in rows), "repair changed prompts",
              sum(r["repaired"]["prompt_sha256"] != r["adaptive"]["prompt_sha256"] for r in rows), flush=True)
    else:
        print(dataset, "fixed archive matches",
              sum(r["fixed"]["prompt_sha256"] == r["previous_prompt_sha256"] for r in rows),
              "mean passages", [round(mean(len(r[arm]["sources"]) for r in rows), 2) for arm in ARMS], flush=True)
    write_json(output / dataset / "prepared.json", {
        "protected": frozen, "code": implementation, "bridge_config": settings,
        "minimum_gain": MIN_GAIN, "max_context_tokens": CONFIG.max_context_tokens, "rows": rows,
        "expansion": asdict(expansion) if expansion is not None else None,
        **({"repair": asdict(repair)} if repair is not None else {}),
        **({"direct_evidence": asdict(ranker.config)} if ranker is not None else {}),
        **({"fact_span": asdict(fact_span)} if fact_span is not None else {}),
    })


def distribution(values):
    return {"mean": mean(values), "p95": float(np.percentile(values, 95))}


def summarize(dataset, rows, row_answers, old_report, directory):
    from benchmark.evaluate_all_methods import evaluate_single_file, extract_answer_from_text
    from rouge_score.rouge_scorer import RougeScorer

    scores = {}
    predictions = {}
    for arm in ARMS:
        pred = []
        for i, row in enumerate(rows):
            payload = row[arm]
            answer, reused = row_answers[(dataset, i, arm)]
            assert answer["prompt_sha256"] == sha(payload["prompt"]) == payload["prompt_sha256"]
            assert answer["response_model"] == MODEL and answer["finish_reason"] == "stop"
            pred.append({key: value for key, value in payload.items() if key != "prompt"} | answer |
                        {"question_index": i, "question": row["question"], "expected_answer": row["expected_answer"],
                         "archive_answer_reused": reused, "retrieval_time": payload["complete_s"]})
        path = directory / f"{arm}_predictions.json"
        write_json(path, pred)
        predictions[arm] = pred
        if arm == "fixed" and all(row["archive_answer_reused"] for row in pred):
            metrics = old_report["metrics"]
        else:
            evaluation = evaluate_single_file(str(path), f"{dataset} {arm} passage selection")
            assert evaluation["samples"] == 100
            metrics = {name: evaluation[name] for name in QUALITY}
            assert all(math.isfinite(value) for value in metrics.values())
        scores[arm] = {"metrics": metrics, "complete_retrieval_s": distribution([r["complete_s"] for r in pred]),
                       "selection_s": distribution([r["select_s"] for r in pred]),
                       "facet_support": mean(r["facet_support"] for r in pred),
                       "query_term_coverage": mean(r["query_term_coverage"] for r in pred),
                       "mean_evidence_tokens": mean(r["context_tokens"] for r in pred),
                       "mean_passages": mean(len(r["sources"]) for r in pred),
                       "archive_answers_reused": sum(r["archive_answer_reused"] for r in pred)}
    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    changes = []
    for before, after in zip(predictions["fixed"], predictions["adaptive"], strict=True):
        reference = before["expected_answer"]
        prev, new = (scorer.score(reference, extract_answer_from_text(r["answer"]))["rouge1"].fmeasure
                     for r in (before, after))
        changes.append(new - prev)
    changes = np.asarray(changes)
    delta = {metric: scores["adaptive"]["metrics"][metric] - scores["fixed"]["metrics"][metric] for metric in QUALITY}
    assert abs(changes.mean() - delta["ROUGE-1"]) < 1e-10
    rng = np.random.default_rng(42)
    samples = changes[rng.integers(0, len(changes), size=(10000, len(changes)))].mean(axis=1)
    return {"samples": len(rows), **scores, "delta": delta,
            "rouge1_delta_ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
            "mean_paired_selection_delta_s": mean(r["adaptive"]["select_s"] - r["fixed"]["select_s"] for r in rows),
            "shared_candidate_s": distribution([r["candidate_s"] for r in rows]),
            "changed_prompts": sum(r["adaptive"]["prompt_sha256"] != r["fixed"]["prompt_sha256"] for r in rows)}


def evaluate(workers):
    api = SharedAPI()
    if api.model != MODEL or urlsplit(api.base).hostname != "maas.tatucloud.com":
        raise RuntimeError("Expected the same DeepSeek API and model as the fixed experiment")
    archived = read_json(PREVIOUS / "answer_checkpoint.json")
    old_report = read_json(PREVIOUS / "report.json")["benchmarks"]
    all_rows, reused, pending, task_for = {}, {}, {}, {}
    for dataset in DATASETS:
        data = read_json(OUTPUT / dataset / "prepared.json")
        assert data["code"] == code_identity()
        assert data["minimum_gain"] == MIN_GAIN and data["max_context_tokens"] == CONFIG.max_context_tokens
        verify_files(data["protected"])
        rows = data["rows"]
        assert [row["index"] for row in rows] == list(range(100))
        all_rows[dataset] = rows
        for i, row in enumerate(rows):
            prior = archived[f"{dataset}:bridge-coverage-v1:{i}"]
            assert prior["prompt_sha256"] == row["previous_prompt_sha256"]
            for arm in ARMS:
                key = (dataset, i, arm)
                artifact = row[arm]
                if artifact["prompt_sha256"] == prior["prompt_sha256"]:
                    reused[key] = (prior, True)
                else:
                    task = f"{dataset}:adaptive-study:{i}:{artifact['prompt_sha256']}"
                    pending[task] = {"task_id": task, "prompt": artifact["prompt"],
                                     "prompt_sha256": artifact["prompt_sha256"]}
                    task_for[key] = task
    print("Verified archived answers reused", len(reused), "new API prompts", len(pending), flush=True)
    fresh = generate(api, list(pending.values()), OUTPUT, workers) if pending else {}
    joined = reused | {key: (fresh[task], False) for key, task in task_for.items()}
    assert len(joined) == 800
    result = {"model": MODEL, "budget": CONFIG.max_context_tokens, "minimum_gain": MIN_GAIN,
              "new_api_answers": len(fresh), "archived_answers_reused": len(reused), "benchmarks": {}}
    for dataset, rows in all_rows.items():
        report = summarize(dataset, rows, joined, old_report[dataset], OUTPUT / dataset)
        result["benchmarks"][dataset] = report
        write_json(OUTPUT / "report.json", result)
        print(dataset, "ROUGE-1", [report[arm]["metrics"]["ROUGE-1"] for arm in ARMS],
              "95% CI", report["rouge1_delta_ci95"], flush=True)
    verify_files(data["protected"] | data["code"])


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    settings = configure()["bridge_config"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    with (OUTPUT / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "prepare":
            frozen, implementation = protected(), code_identity()
            for dataset in DATASETS:
                prepare(dataset, frozen, implementation, settings)
        else:
            evaluate(args.workers)


if __name__ == "__main__":
    main()
