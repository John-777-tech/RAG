"""Network-free paired replay of the same Tree RAG code at two root limits."""

import argparse
import fcntl
import json
from pathlib import Path
import statistics
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.run_uncapped_tree import (
    Corpus, GenerationCorpus, GenerationPrompt, OUTPUT as PREVIOUS, PromptBuilder, assets, digest,
    get_model, load_relations, protection, question, read_json, scope_of, sha, write_json,
)
from benchmark.uncapped_tree_forest import PackedTreeForest, TreeRun


OUT = PREVIOUS.parent / "bridge-tree-paired-timing"
DATASETS = ("aeslc", "dart", "medqa")
ARMS = ("capped_51", "no_root_limit")
FIELDS = ("encode_s", "dense_s", "zip_stage_s", "prompt_s", "complete_s")


def recorded_artifacts(dataset):
    paths = [PREVIOUS / "Tree_RAG_Unlimited_Roots_Results.json"]
    paths.extend(PREVIOUS / dataset / name for name in ("forest.npz", "prepared.json", "report.json", "answer_checkpoint.json"))
    paths.extend((ROOT / "benchmark") / name for name in ("uncapped_tree_forest.py", "run_uncapped_tree.py",
                                                          "replay_tree_root_limit_paired.py"))
    return protection() | {str(path): digest(path) for path in paths}


def distribution(values):
    from numpy import percentile

    return {"mean": statistics.mean(values), "p50": statistics.median(values),
            "p95": float(percentile(values, 95))}


def run(dataset, output):
    import numpy as np

    protected = recorded_artifacts(dataset)
    panel_path, archived_path, relation_dir = assets(dataset)
    panel = read_json(panel_path)
    archived = sorted(read_json(archived_path), key=lambda row: row.get("question_index", 0))
    reference = read_json(PREVIOUS / dataset / "prepared.json")["rows"]
    assert len(panel) == len(archived) == len(reference) == 100
    native = dataset in ("aeslc", "dart")
    corpus = GenerationCorpus(dataset) if native else Corpus(dataset)
    if native:
        corpus.load_vectors()
    corpus.warm_dense()
    builder = GenerationPrompt(dataset) if native else PromptBuilder()
    pairs = [pair for group in load_relations(corpus).values() for pair in group]
    assert len(pairs) == read_json(relation_dir / "manifest.json")["supported_relations"]
    runner = TreeRun(pairs)
    expanded = runner.forest
    capped = PackedTreeForest(pairs, root_limit=51)
    indexes = dict(zip(ARMS, (capped, expanded), strict=True))
    assert capped.names == expanded.names
    assert capped.tree_count == 51 and expanded.tree_count > capped.tree_count
    assert np.array_equal(capped.offsets, expanded.offsets[:len(capped.offsets)])
    named_arrays = {"entities": "entities", "offsets": "offsets", "parents": "parents",
                    "first_child": "child_start", "child_count": "child_count"}
    with np.load(PREVIOUS / dataset / "forest.npz") as old:
        for key, name in named_arrays.items():
            original = getattr(capped, name)
            rebuilt = getattr(expanded, name)
            assert np.array_equal(original, rebuilt[:len(original)])
            assert np.array_equal(old[key], rebuilt)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    model = get_model()

    def measure(i, arm):
        item = panel[i]
        query = item["input"] if native else question(item)
        scope = "" if native else scope_of(item, dataset)
        assert query == reference[i]["question"] == archived[i]["question"]
        runner.forest = indexes[arm]
        started = time.perf_counter()
        vector = model.encode([query], normalize_embeddings=True)[0]
        encoded = time.perf_counter()
        evidence = corpus.raw_evidence(corpus.dense_ids(vector, scope))
        dense = time.perf_counter()
        contexts, stages = runner.contexts(query)
        chars = len("\n---\n".join(contexts))
        searched = time.perf_counter()
        evidence.sections["Logical Relations and Abstracts"].extend(contexts)
        prompt, tokens = builder.build(query, evidence)
        finished = time.perf_counter()
        assert evidence.sources == reference[i]["retrieved_sources"] == archived[i]["retrieved_sources"]
        times = {"encode_s": encoded - started, "dense_s": dense - encoded,
                 "zip_stage_s": searched - dense, "prompt_s": finished - searched, "complete_s": finished - started}
        assert abs(sum(times[field] for field in FIELDS[:-1]) - times["complete_s"]) < 1e-9
        assert sum(stages[key] for key in ("ner_s", "lookup_s", "context_rank_s")) <= times["zip_stage_s"] + 1e-9
        old = archived[i] if arm == "capped_51" else reference[i]
        return times | stages | {"prompt_sha256": sha(prompt), "context_tokens": tokens, "relation_chars": chars,
                                 "matches_saved_prompt": sha(prompt) == old["prompt_sha256"]}

    for i in range(2):
        for arm in ARMS if i == 0 else ARMS[::-1]:
            measure(i, arm)
    rows = []
    with (output / "timings.jsonl").open("w") as log:
        for i in range(len(panel)):
            order = ARMS if i % 2 == 0 else ARMS[::-1]
            measured = {arm: measure(i, arm) for arm in order}
            assert measured[ARMS[0]]["query_entities"] == measured[ARMS[1]]["query_entities"]
            row = {"question_index": i, "order": order, **measured}
            log.write(json.dumps(row) + "\n")
            log.flush()
            rows.append(row)
            if (i + 1) % 10 == 0:
                print(dataset, "paired", i + 1, flush=True)

    assert protected == recorded_artifacts(dataset)
    summary = {}
    for arm, forest in indexes.items():
        selected = [row[arm] for row in rows]
        summary[arm] = {"index": forest.describe(), "timing": {
            field: distribution([row[field] for row in selected])
            for field in FIELDS + ("ner_s", "lookup_s", "context_rank_s")
        }, "matched_questions": sum(row["matched_nodes"] > 0 for row in selected),
            "mean_candidate_contexts": statistics.mean(row["unique_candidate_contexts"] for row in selected),
            "matches_saved_prompts": sum(row["matches_saved_prompt"] for row in selected),
            "different_saved_prompt_indices": [i for i, row in enumerate(selected) if not row["matches_saved_prompt"]]}
    diffs = np.asarray([row["no_root_limit"]["zip_stage_s"] - row["capped_51"]["zip_stage_s"] for row in rows])
    bootstrap = np.random.default_rng(42).choice(diffs, size=(10000, len(diffs))).mean(axis=1)
    report = {"dataset": dataset, "samples": len(rows), "api_calls": 0,
              "protocol": "Warm serial paired replay, alternating order. Same FIFO scan, NER and reranker; "
                          "only the root limit varies. Original 2M-node budget applies to both arms.",
              "stage_boundary": "After dense passage search to completion of entity recognition, "
                                "FIFO lookup and relation reranking, before final prompt assembly.",
              "arms": summary, "unlimited_minus_51": distribution(diffs.tolist()),
              "paired_mean_diff_ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
              "slower_questions": int((diffs > 0).sum()), "protected_files_verified": len(protected)}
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
    target = OUT / args.dataset
    target.mkdir(parents=True, exist_ok=True)
    with (target / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.dataset, target)


if __name__ == "__main__":
    main()
