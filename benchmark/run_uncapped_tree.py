"""Build and evaluate only the uncapped-root Tree RAG variant."""

import argparse
import fcntl
from pathlib import Path
import statistics
import sys
import time
from urllib.parse import urlsplit
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.run_generation_benchmarks import (
    GenerationCorpus, GenerationPrompt, QUALITY, RUN as GENERATION, digest,
)
from benchmark.run_zip_entity_study import STUDY, generate, question, scope_of
from benchmark.same_api_common import Corpus, PromptBuilder, SharedAPI, get_model, read_json, sha, write_json
from benchmark.uncapped_tree_forest import PackedTreeForest, TreeRun
from benchmark.zip_entity_retrievers import load_relations, recognize


PROJECT = ROOT.parents[2]
OUTPUT = PROJECT / "outputs/bridge-tree-unlimited-roots"
DATASETS = ("aalcr", "medqa", "aeslc", "dart")
VERSION = "tree-bfs-unlimited-roots-v1"
MODEL = "deepseek-v4.1-flash"
SMOKE = (0, 24, 49, 74, 99)


def assets(dataset):
    if dataset in ("aeslc", "dart"):
        old = GENERATION / dataset
        return (old / "test_panel.json", old / "tree_bfs_predictions.json", old / "relations-v2")
    old = STUDY / "indexes" / dataset
    if dataset == "aalcr":
        reference = PROJECT / "outputs/bridge-aalcr-global-evaluation/aalcr_tree_bfs_predictions.json"
    else:
        reference = ROOT / "work/zip_entity_fifo_study/full/medqa_tree_bfs_predictions.json"
    return (STUDY / f"full_{dataset}_100_manifest.json", reference, old / "relations-v2")


def protection():
    out = PROJECT / "outputs"
    paths = [*out.joinpath("bridge-latest-main-table").glob("*.pdf"),
             out / "same-api-100/same_api_100_results.json",
             out / "bridge-zip-entity-comparison/comparison_results.json",
             out / "bridge-paper-timing-remeasurement/结果汇总.json",
             out / "bridge-aalcr-global-evaluation/report.json",
             out / "bridge-aalcr-graph-evidence-fix/report.json",
             out / "bridge-aalcr-raptor-quality-audit/AALCR_Bridge_RAG_Direct_Answer_Retest.json",
             out / "bridge-generation-quality-audit/AESLC_DART_Bridge_RAG_Quality_Retest.json"]
    for dataset in DATASETS:
        panel, previous, relations = assets(dataset)
        paths.extend([panel, previous, relations / "manifest.json", relations / "relations.sqlite"])
        if dataset in ("aeslc", "dart"):
            paths.extend((GENERATION / dataset).glob("*_predictions.json"))
    return {str(path): digest(path) for path in paths}


def timing(rows, key):
    import numpy as np

    values = [row[key] for row in rows]
    return {"mean": statistics.mean(values), "p95": float(np.percentile(values, 95))}


def verify_capped(dataset, pairs, runner, panel, texts, corpus, builder):
    from queue import SimpleQueue
    from rag_base.rag_complete import rank_contexts
    from trag_tree import tree
    from benchmark.zip_entity_retrievers import build_tree_forest

    tree.Queue = SimpleQueue
    legacy = build_tree_forest(pairs)
    packed = PackedTreeForest(pairs, root_limit=51)
    assert packed.tree_count == len(legacy) == 51
    assert packed.describe()["tree_total_nodes"] == sum(len(t.all_nodes) for t in legacy)
    assert packed.describe()["tree_unique_nodes"] == len(set().union(*(t.all_nodes for t in legacy)))
    for i in SMOKE:
        text = texts[i]
        terms = recognize(runner.nlp, text.lower().strip())
        expected = [hit.get_context() for root in legacy for entity in terms if (hit := root.bfs_search(entity)) is not None]
        received = [packed.context(pos) for pos in packed.hits(terms)]
        assert received == expected, (dataset, i, "FIFO context mismatch")
        from benchmark.uncapped_tree_forest import rank_repeated_contexts
        wanted = rank_contexts(text, expected, len(legacy) * len(terms))
        found = rank_repeated_contexts(text, received, len(legacy) * len(terms))
        assert found == wanted, (dataset, i, "ranking mismatch")
        scope = "" if dataset in ("aeslc", "dart") else scope_of(panel[i], dataset)
        vector = get_model().encode([text], normalize_embeddings=True)[0]
        evidence = corpus.raw_evidence(corpus.dense_ids(vector, scope))
        evidence.sections["Logical Relations and Abstracts"].extend(found)
        prompt, _ = builder.build(text, evidence)
        yield i, sha(prompt)


def prepare(dataset, folder):
    import numpy as np

    panel_path, previous_path, relation_dir = assets(dataset)
    panel = read_json(panel_path)
    archived = sorted(read_json(previous_path), key=lambda row: row.get("question_index", 0))
    assert len(panel) == len(archived) == 100
    generation = dataset in ("aeslc", "dart")
    texts = [row["input"] if generation else question(row) for row in panel]
    assert texts == [row["question"] for row in archived]
    corpus = GenerationCorpus(dataset) if generation else Corpus(dataset)
    if generation:
        corpus.load_vectors()
    corpus.warm_dense()
    builder = GenerationPrompt(dataset) if generation else PromptBuilder()
    grouped = load_relations(corpus)
    pairs = [pair for group in grouped.values() for pair in group]
    assert len(pairs) == read_json(relation_dir / "manifest.json")["supported_relations"]
    begin = time.perf_counter()
    runner = TreeRun(pairs)
    nf = runner.forest
    build_s = time.perf_counter() - begin
    index = nf.describe()
    print(dataset, "built", index, flush=True)
    np.savez_compressed(folder / "forest.npz", entities=nf.entities, offsets=nf.offsets, parents=nf.parents,
                        first_child=nf.child_start, child_count=nf.child_count)
    write_json(folder / "entities.json", nf.names)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    checked = {i: h == archived[i]["prompt_sha256"] for i, h in
               verify_capped(dataset, pairs, runner, panel, texts, corpus, builder)}
    print(dataset, "legacy capped prompt verification", checked, flush=True)

    model = get_model()
    def measure(i):
        item, text = panel[i], texts[i]
        scope = "" if generation else scope_of(item, dataset)
        ref = item["answer"] if generation else item.get("answer", item.get("expected_answer"))
        assert archived[i]["expected_answer"] == ref
        start = time.perf_counter()
        vector = model.encode([text], normalize_embeddings=True)[0]
        encoded = time.perf_counter()
        evidence = corpus.raw_evidence(corpus.dense_ids(vector, scope))
        dense = time.perf_counter()
        contexts, counters = runner.contexts(text)
        relation_chars = len("\n---\n".join(contexts))
        searched = time.perf_counter()
        evidence.sections["Logical Relations and Abstracts"].extend(contexts)
        prompt, tokens = builder.build(text, evidence)
        finished = time.perf_counter()
        assert evidence.sources == archived[i]["retrieved_sources"], (dataset, i, "dense evidence changed")
        return {"task_id": f"{dataset}:{VERSION}:{i}", "dataset": dataset, "method": VERSION, "question_index": i,
                "question": text, "expected_answer": ref, "prompt": prompt, "prompt_sha256": sha(prompt),
                "retrieved_sources": evidence.sources, "retrieval_diagnostics": counters, "context_tokens": tokens,
                "relation_text_chars": relation_chars, "zip_stage_s": searched - dense, "retrieval_time": finished - start,
                "encode_s": encoded - start, "dense_s": dense - encoded, "prompt_s": finished - searched}

    measure(SMOKE[0])
    smoke = [measure(i) for i in SMOKE]
    assert any(r["retrieval_diagnostics"]["matched_nodes"] for r in smoke), dataset
    write_json(folder / "smoke.json", {"index": index, "zip_stage_s": timing(smoke, "zip_stage_s"),
               "full_retrieval_s": timing(smoke, "retrieval_time"), "capped_prompt_matches": checked,
               "capped_fifo_and_rank_exact": len(checked),
               "samples": [{key: value for key, value in row.items() if key != "prompt"} for row in smoke]})
    print(dataset, "smoke ready", timing(smoke, "zip_stage_s"), flush=True)
    rows = []
    for i in range(len(panel)):
        row = measure(i)
        if i in SMOKE:
            saved = next(r for r in smoke if r["question_index"] == i)
            assert row["prompt_sha256"] == saved["prompt_sha256"]
        rows.append(row)
        if (i + 1) % 20 == 0:
            print(dataset, "formal retrieval", i + 1, flush=True)
    write_json(folder / "prepared.json", {"index": index, "build_s": build_s, "rows": rows,
                                          "capped_prompt_matches": checked, "protected": protection()})


def evaluate(dataset, folder, workers):
    import math
    from dotenv import load_dotenv
    from benchmark.evaluate_all_methods import evaluate_single_file

    prepared_path = folder / "prepared.json"
    prepared = read_json(prepared_path)
    assert prepared["protected"] == protection()
    rows = prepared["rows"]
    load_dotenv(ROOT / ".env")
    api = SharedAPI()
    assert api.model == MODEL and urlsplit(api.base).hostname == "maas.tatucloud.com"
    identity = {"version": VERSION, "model": MODEL, "temperature": 0, "prepared_sha256": digest(prepared_path)}
    if (folder / "identity.json").exists():
        assert read_json(folder / "identity.json") == identity
    write_json(folder / "identity.json", identity)
    if not (folder / "answer_checkpoint.json").exists():
        generate(api, [rows[i] for i in SMOKE], folder, workers=len(SMOKE))
    answers = generate(api, rows, folder, workers=workers)
    predictions = []
    assert sorted(row["question_index"] for row in rows) == list(range(100))
    for row in rows:
        response = answers[row["task_id"]]
        assert sha(row["prompt"]) == row["prompt_sha256"] == response["prompt_sha256"]
        assert abs(row["retrieval_time"] - sum(row[key] for key in ("encode_s", "dense_s", "zip_stage_s", "prompt_s"))) < 1e-8
        predictions.append({key: value for key, value in row.items() if key != "prompt"} | response |
                           {"time": row["retrieval_time"] + response["generation_time"]})
    path = folder / "predictions.json"
    write_json(path, predictions)
    report = evaluate_single_file(str(path), f"{dataset} Tree RAG without root cap")
    assert report["samples"] == len(answers) == 100 and all(math.isfinite(report[key]) for key in QUALITY)
    assert prepared["protected"] == protection()
    write_json(folder / "report.json", {"dataset": dataset, "samples": 100, "model": MODEL, "index": prepared["index"],
        "metrics": {name: report[name] for name in QUALITY}, "zip_stage": timing(rows, "zip_stage_s"),
        "complete_retrieval": timing(rows, "retrieval_time"), "matched_questions": sum(
            row["retrieval_diagnostics"]["matched_nodes"] > 0 for row in rows),
        "mean_diagnostics": {key: statistics.mean(row["retrieval_diagnostics"][key] for row in rows)
                             for key in rows[0]["retrieval_diagnostics"]},
        "protected_files_verified": len(prepared["protected"]), "capped_prompt_matches": prepared["capped_prompt_matches"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    folder = OUTPUT / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "prepare":
            prepare(args.dataset, folder)
        else:
            evaluate(args.dataset, folder, args.workers)


if __name__ == "__main__":
    main()
