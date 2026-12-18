"""Audit the Tree RAG forest and timings behind the four published rows."""

import argparse
from collections import defaultdict
import fcntl
from math import isclose
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.replay_tree_root_limit_paired import distribution, recorded_artifacts
from benchmark.retest_tree_fresh_questions import OUT as FRESH, make_panel
from benchmark.run_uncapped_tree import (
    GenerationCorpus, Corpus, GenerationPrompt, PromptBuilder, OUTPUT as TREE, assets,
    digest, get_model, load_relations, question, read_json, scope_of, sha, write_json,
)
from benchmark.uncapped_tree_forest import TreeRun
from benchmark.zip_entity_retrievers import ROOT_SEED, TREE_NODE_LIMIT


DATASETS = ("aalcr", "medqa", "aeslc", "dart")
OUT = TREE.parent / "bridge-tree-main-table-audit"
PDF = TREE.parent / "bridge-latest-main-table/Bridge-RAG_Main_Results_Four_Benchmarks_Main_Table_Updated.pdf"
SAMPLE = tuple(range(0, 100, 10))
ARRAYS = {"entities": "entities", "offsets": "offsets", "parents": "parents",
          "first_child": "child_start", "child_count": "child_count"}


def python_fifo(root, adjacency, start):
    queue = [root]
    seen = {root}
    parents = [-1]
    first, counts = [], []
    for head, node in enumerate(queue, start):
        first.append(start + len(queue))
        successors = [child for child in adjacency.get(node, ()) if child not in seen]
        seen.update(successors)
        queue.extend(successors)
        parents.extend([head] * len(successors))
        counts.append(len(successors))
    return {"entities": queue, "parents": parents, "first_child": first, "child_count": counts}


def verify_structure(forest, pairs, directory):
    import numpy as np

    names = read_json(directory / "entities.json")
    roots = sorted({obj for _, obj in pairs} - {sub for sub, _ in pairs})
    random.Random(ROOT_SEED).shuffle(roots)
    assert names == forest.names
    entity_ids = {name: i for i, name in enumerate(names)}
    children = defaultdict(set)
    for sub, obj in pairs:
        children[entity_ids[obj]].add(entity_ids[sub])
    adjacency = {node: sorted(values) for node, values in children.items()}

    with np.load(directory / "forest.npz") as archived:
        for key, prop in ARRAYS.items():
            assert np.array_equal(archived[key], getattr(forest, prop)), key
        offsets = archived["offsets"]
        assert forest.candidate_roots == len(roots)
        assert 51 < forest.tree_count == len(offsets) - 1 <= len(roots)
        assert len(archived["entities"]) == int(offsets[-1]) <= TREE_NODE_LIMIT
        packed = {key: archived[key] for key in ARRAYS if key != "offsets"}
        for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            reference = python_fifo(entity_ids[roots[i]], adjacency, int(start))
            for key, expected in reference.items():
                assert np.array_equal(packed[key][start:end], expected), (i, key)
        rejected_size = None
        if forest.tree_count < len(roots):
            rejected = entity_ids[roots[forest.tree_count]]
            rejected_size = len(python_fifo(rejected, adjacency, int(offsets[-1]))["entities"])
            assert int(offsets[-1]) + rejected_size > TREE_NODE_LIMIT
        assert forest.node_budget_hit == (rejected_size is not None)
    return forest.describe() | {"all_stored_trees_match_independent_python_fifo": True,
                                "next_tree_nodes": rejected_size, "unique_relation_pairs": len(set(pairs))}


def verify_timing(rows, forest, *, fresh):
    assert len(rows) == 100
    keys = ("encode_s", "dense_s", "zip_stage_s", "prompt_s")
    full = "complete_s" if fresh else "retrieval_time"
    for i, row in enumerate(rows):
        diag = row if fresh else row["retrieval_diagnostics"]
        assert all(row[key] >= 0 for key in keys)
        assert abs(sum(row[key] for key in keys) - row[full]) < 1e-9, i
        assert all(diag[key] >= 0 for key in ("ner_s", "lookup_s", "context_rank_s"))
        assert sum(diag[key] for key in ("ner_s", "lookup_s", "context_rank_s")) <= row["zip_stage_s"] + 1e-9
        assert diag["ner_calls"] == 1 and diag["logical_lookup_calls"] == diag["query_entities"] * forest.tree_count
        assert 0 <= diag["matched_nodes"] <= diag["logical_lookup_calls"]
        if not fresh:
            assert row["question_index"] == i
            assert sha(row["prompt"]) == row["prompt_sha256"]
    return {"samples": len(rows), "stage_s": distribution([row["zip_stage_s"] for row in rows]),
            "complete_s": distribution([row[full] for row in rows]), "all_stage_sums_verified": True}


def table_value(dataset):
    text = subprocess.check_output(["pdftotext", "-layout", "-f", "1", "-l", "1", str(PDF), "-"],
                                   text=True)
    lines = [line for line in text.splitlines() if re.search(r"Tree RAG \(BFS\)\*?\s+0\.\d+", line)]
    assert len(lines) == 4
    line = lines[DATASETS.index(dataset)]
    assert line.strip().casefold().startswith((dataset, "tree rag"))
    return line.split()[-1]


def run(dataset, target):
    baseline = recorded_artifacts(dataset)
    baseline[str(PDF)] = digest(PDF)
    is_fresh = dataset in ("aeslc", "dart")
    original = read_json(TREE / dataset / "prepared.json")
    original_rows = original["rows"]
    corpus = GenerationCorpus(dataset) if is_fresh else Corpus(dataset)
    if is_fresh:
        corpus.load_vectors()
        archive = FRESH / dataset / "optimized_rows.json"
        baseline[str(archive)] = digest(archive)
        rows = read_json(archive)["fresh"]
        panels, _ = make_panel(dataset)
        panel = panels["fresh"]
        assert [r["input_sha256"] for r in rows] == [item["input_sha256"] for item in panel]
        assert [r["id"] for r in rows] == [item["id"] for item in panel]
        report_path = FRESH / "Tree_RAG_Fresh_100_Timing.json"
        report = read_json(report_path)["datasets"][dataset]
        summary = report["optimized"]["fresh"]["zip_stage_s"]
    else:
        panel = read_json(assets(dataset)[0])
        rows = original_rows
        assert [row["question"] for row in rows] == [question(item) for item in panel]
        report_path = TREE / dataset / "report.json"
        summary = read_json(report_path)["zip_stage"]
    baseline[str(report_path)] = digest(report_path)
    assert len(panel) == 100

    pairs = [pair for group in load_relations(corpus).values() for pair in group]
    assert len(pairs) == read_json(assets(dataset)[2] / "manifest.json")["supported_relations"]
    runner = TreeRun(pairs)
    structure = verify_structure(runner.forest, pairs, TREE / dataset)
    assert all(structure[key] == value for key, value in original["index"].items())
    original_timing = verify_timing(original_rows, runner.forest, fresh=False)
    selected_timing = verify_timing(rows, runner.forest, fresh=is_fresh)
    assert all(isclose(selected_timing["stage_s"][key], value, rel_tol=0, abs_tol=1e-12)
               for key, value in summary.items()), (selected_timing, summary)
    printed = table_value(dataset)
    assert printed == f"{summary['mean']:.4f}" + ("†" if is_fresh else "")
    print(dataset, "verified saved forest and timings", structure, printed, flush=True)

    corpus.warm_dense()
    builder = GenerationPrompt(dataset) if is_fresh else PromptBuilder()
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    model = get_model()

    def measure(i):
        item, expected = panel[i], rows[i]
        query = item["input"] if is_fresh else question(item)
        scope = "" if is_fresh else scope_of(item, dataset)
        started = time.perf_counter()
        vector = model.encode([query], normalize_embeddings=True)[0]
        encoded = time.perf_counter()
        evidence = corpus.raw_evidence(corpus.dense_ids(vector, scope))
        dense = time.perf_counter()
        contexts, diagnostics = runner.contexts(query)
        chars = len("\n---\n".join(contexts))
        searched = time.perf_counter()
        evidence.sections["Logical Relations and Abstracts"].extend(contexts)
        prompt, tokens = builder.build(query, evidence)
        finished = time.perf_counter()
        assert sha(prompt) == expected["prompt_sha256"] and tokens == expected["context_tokens"]
        relation_field = "relation_chars" if is_fresh else "relation_text_chars"
        assert chars == expected[relation_field] and evidence.sources
        if not is_fresh:
            assert evidence.sources == expected["retrieved_sources"]
        old_diag = expected if is_fresh else expected["retrieval_diagnostics"]
        for key in ("query_entities", "matched_nodes", "ranked_contexts", "logical_lookup_calls"):
            assert diagnostics[key] == old_diag[key], (dataset, i, key)
        measured = {"encode_s": encoded - started, "dense_s": dense - encoded, "zip_stage_s": searched - dense,
                    "prompt_s": finished - searched, "complete_s": finished - started}
        return {"index": i, "recorded_zip_stage_s": expected["zip_stage_s"], **measured}

    measure(0)
    replay = [measure(i) for i in SAMPLE]
    assert all(digest(Path(path)) == checksum for path, checksum in baseline.items())
    result = {"dataset": dataset, "main_table_time": printed, "uses_fresh_panel": is_fresh,
              "api_calls": 0, "index": structure, "quality_run_archived_timing": original_timing,
              "main_table_archived_timing": selected_timing,
              "quality_run_items_without_dense_passage_in_final_prompt": sum(
                  "\n[Factual Evidence]\n(none)\n" in row["prompt"] for row in original_rows),
              "same_input_replay": {"samples": len(replay), "all_prompts_match": True,
                 "recorded_stage_s": distribution([r["recorded_zip_stage_s"] for r in replay]),
                 "replayed_stage_s": distribution([r["zip_stage_s"] for r in replay]), "rows": replay},
              "protected_files_verified": len(baseline)}
    write_json(target / "report.json", result)
    print(dataset, "replay done", result["same_input_replay"]["recorded_stage_s"],
          result["same_input_replay"]["replayed_stage_s"], flush=True)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()

    def disallow_network(event, _):
        if event == "socket.connect":
            raise RuntimeError("The Tree RAG audit runs offline")

    sys.addaudithook(disallow_network)
    torch.set_num_threads(1)
    target = OUT / args.dataset
    target.mkdir(parents=True, exist_ok=True)
    with (target / "lock").open("a") as handle, threadpool_limits(1):
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.dataset, target)


if __name__ == "__main__":
    main()
