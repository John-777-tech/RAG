"""Recheck Tree RAG latency on disjoint official AESLC and DART test panels."""

import argparse
import fcntl
from pathlib import Path
import random
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.generation_benchmark_data import native_examples, read_split
from benchmark.replay_tree_root_limit_paired import OUT as PAIRED, distribution, recorded_artifacts
from benchmark.run_uncapped_tree import (
    GenerationCorpus, GenerationPrompt, OUTPUT as PREVIOUS, assets, digest, get_model,
    load_relations, read_json, sha, write_json,
)
from benchmark.uncapped_tree_forest import TreeRun


OUT = PREVIOUS.parent / "bridge-tree-fresh-timing"
DATASETS = ("aeslc", "dart")
FRESH_SEED = 1729
PANELS = ("original", "fresh")
PHASES = ("encode_s", "dense_s", "zip_stage_s", "prompt_s", "complete_s")


def protected(dataset):
    original = PAIRED / "Tree_RAG_Same_BFS_Paired_Timing.json"
    return recorded_artifacts(dataset) | {str(original): digest(original)}


def make_panel(dataset):
    original = read_json(assets(dataset)[0])
    original_keys = {item["input_sha256"] for item in original}
    assert len(original) == len(original_keys) == 100
    path, raw = read_split(dataset, "test")
    corpus_manifest = read_json(assets(dataset)[0].with_name("dataset_manifest.json"))
    assert digest(path) == corpus_manifest["raw_sha256"]["test"]
    eligible = {}
    for item in native_examples(dataset, raw, "test"):
        if item["input_sha256"] not in original_keys:
            eligible.setdefault(item["input_sha256"], item)
    fresh = random.Random(FRESH_SEED).sample(list(eligible.values()), 100)
    keys = {item["input_sha256"] for item in fresh}
    assert len(keys) == 100 and not keys & original_keys
    return {"original": original, "fresh": fresh}, len(eligible)


def run(dataset, output):
    from queue import SimpleQueue
    from benchmark import zip_entity_retrievers as zip_tree
    from trag_tree import tree
    from rag_base.rag_complete import rank_contexts

    baseline_hashes = protected(dataset)
    panels, eligible = make_panel(dataset)
    sources = [item for group in panels.values() for item in group]
    corpus = GenerationCorpus(dataset)
    corpus.load_vectors()
    corpus.warm_dense()
    training_keys = {row["input_sha256"] for row in read_json(corpus.directory / "train_examples.json")}
    assert len(training_keys) == 1000 and not training_keys & {item["input_sha256"] for item in sources}
    pairs = [pair for group in load_relations(corpus).values() for pair in group]
    current = TreeRun(pairs)
    index = current.forest.describe()
    assert index == read_json(PREVIOUS / dataset / "prepared.json")["index"]
    assert index["trees"] == index["candidate_roots"] and not index["node_budget_hit"]
    builder = GenerationPrompt(dataset)
    model = get_model()
    saved = read_json(PREVIOUS / dataset / "prepared.json")["rows"]
    warnings.filterwarnings("ignore", message=r"\[W036\].*")

    def measure(item, retrieve):
        query = item["input"]
        started = time.perf_counter()
        vector = model.encode([query], normalize_embeddings=True)[0]
        encoded = time.perf_counter()
        evidence = corpus.raw_evidence(corpus.dense_ids(vector, ""))
        dense = time.perf_counter()
        contexts, counters = retrieve(query)
        relation_chars = len("\n---\n".join(contexts))
        searched = time.perf_counter()
        evidence.sections["Logical Relations and Abstracts"].extend(contexts)
        prompt, tokens = builder.build(query, evidence)
        finished = time.perf_counter()
        assert evidence.sources
        times = {"encode_s": encoded - started, "dense_s": dense - encoded,
                 "zip_stage_s": searched - dense, "prompt_s": finished - searched, "complete_s": finished - started}
        assert abs(sum(times[key] for key in PHASES[:-1]) - times["complete_s"]) < 1e-9
        return times | counters | {"id": item["id"], "input_sha256": item["input_sha256"],
                                    "prompt_sha256": sha(prompt), "context_tokens": tokens,
                                    "relation_chars": relation_chars, "input_chars": len(query)}

    for cohort in PANELS:
        measure(panels[cohort][0], current.contexts)
    records = {label: [] for label in PANELS}
    for i in range(100):
        for label in PANELS if i % 2 == 0 else PANELS[::-1]:
            row = measure(panels[label][i], current.contexts)
            if label == "original":
                assert row["prompt_sha256"] == saved[i]["prompt_sha256"], (dataset, i)
            records[label].append(row)
        if (i + 1) % 20 == 0:
            print(dataset, "optimized timing pairs", i + 1, flush=True)
    write_json(output / "optimized_rows.json", records)

    # Fixed input-length quintiles sample ordinary and longer inputs without
    # selecting on measured latency or changing the corpus.
    ranked = sorted(range(100), key=lambda i: (len(panels["fresh"][i]["input"]), i))
    selected = [ranked[rank] for rank in (9, 29, 49, 69, 89)]
    legacy = zip_tree.ZipEntityScope.__new__(zip_tree.ZipEntityScope)
    prior_limit = zip_tree.TREE_LIMIT
    try:
        zip_tree.TREE_LIMIT = index["candidate_roots"]
        legacy.forest = zip_tree.build_tree_forest(pairs)
    finally:
        zip_tree.TREE_LIMIT = prior_limit
    tree.Queue = SimpleQueue
    legacy.nlp = current.nlp
    assert len(legacy.forest) == index["trees"]
    assert sum(len(t.all_nodes) for t in legacy.forest) == index["tree_total_nodes"]

    def legacy_retrieve(query):
        return legacy.contexts(query, "tree_bfs", rank_contexts)

    original_engine = []
    for i in selected:
        row = measure(panels["fresh"][i], legacy_retrieve)
        assert row["ner_calls"] == index["trees"]
        assert row["matched_nodes"] == records["fresh"][i]["matched_nodes"]
        row["matches_optimized_prompt"] = row["prompt_sha256"] == records["fresh"][i]["prompt_sha256"]
        original_engine.append(row)
        print(dataset, "legacy diagnostic complete", len(original_engine), row["zip_stage_s"], flush=True)
        write_json(output / "legacy_rows.json", original_engine)
    assert protected(dataset) == baseline_hashes

    summary = {label: {key: distribution([row[key] for row in group])
                       for key in (*PHASES, "input_chars", "ner_s", "lookup_s", "context_rank_s")}
               for label, group in records.items()}
    previous_times = read_json(PAIRED / "Tree_RAG_Same_BFS_Paired_Timing.json")["results"][dataset]
    report = {
        "dataset": dataset, "api_calls": 0, "train_examples": len(training_keys), "index": index,
        "fresh_sampling_seed": FRESH_SEED, "eligible_unique_test_items": eligible,
        "original_and_fresh_samples": [len(records[label]) for label in PANELS],
        "common_normalized_inputs": 0, "original_prompt_hash_matches": len(records["original"]),
        "protocol": "Warm serial local replay with alternating original/fresh order. Identical index and packed BFS. "
                    "The legacy diagnostic runs per-tree NER and per-entity FIFO lookup on five fresh examples.",
        "optimized": summary, "legacy": {
            "samples": len(original_engine), "fresh_panel_indices": selected,
            "timing": {key: distribution([row[key] for row in original_engine])
                       for key in (*PHASES, "ner_s", "lookup_s", "context_rank_s")},
            "optimized_same_five": {key: distribution([records["fresh"][i][key] for i in selected])
                                    for key in PHASES},
            "matches_optimized_prompts": sum(row["matches_optimized_prompt"] for row in original_engine),
        },
        "previous_original_100": previous_times["arms"]["no_root_limit"]["timing"],
        "protected_files_verified": len(baseline_hashes),
    }
    write_json(output / "report.json", report)
    print(dataset, "complete", report, flush=True)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()

    def disallow_network(event, _):
        if event == "socket.connect":
            raise RuntimeError("The timing replay is offline")

    sys.addaudithook(disallow_network)
    torch.set_num_threads(1)
    directory = OUT / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.dataset, directory)


if __name__ == "__main__":
    main()
