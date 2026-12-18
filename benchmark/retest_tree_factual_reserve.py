"""Retest AALCR and MedQA Tree RAG with room for the original passages."""

import argparse
import fcntl
import math
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.replay_tree_root_limit_paired import distribution, recorded_artifacts
from benchmark.run_uncapped_tree import (
    MODEL, OUTPUT as HISTORY, QUALITY, Corpus, PromptBuilder, SharedAPI, TreeRun,
    assets, digest, generate, get_model, load_relations, question, read_json, scope_of,
    sha, write_json,
)


DATASETS = ("aalcr", "medqa")
OUT = HISTORY.parent / "bridge-tree-factual-reserve"
VERSION = "tree-bfs-factual-reserve-v1"
FACTUAL_RESERVE = 2000
FACTUAL_MARKER = "\n[Factual Evidence]\n"
QUESTION_MARKER = "\n\n[Question]\n"
FOREST_ARRAYS = {"entities": "entities", "offsets": "offsets", "parents": "parents",
                 "first_child": "child_start", "child_count": "child_count"}


def archive_hashes():
    paths = [HISTORY.parent / "bridge-tree-main-table-audit/Tree_RAG_Main_Table_Audit.json"]
    for dataset in DATASETS:
        paths.extend(HISTORY / dataset / name for name in ("entities.json", "identity.json", "predictions.json"))
    return recorded_artifacts("aalcr") | recorded_artifacts("medqa") | {
        str(path): digest(path) for path in paths
    }


def verify_history(expected):
    assert all(digest(Path(path)) == checksum for path, checksum in expected.items()), "Historical file changed"


def factual_text(prompt):
    return prompt.split(FACTUAL_MARKER, 1)[1].split(QUESTION_MARKER, 1)[0]


def factual_diagnostics(prompt, original_blocks):
    section = factual_text(prompt)
    included = 0
    characters = 0
    for raw in original_blocks:
        header, _, original = raw.partition("\n")
        if header + "\n" not in section:
            continue
        body = section.split(header + "\n", 1)[1].split("\n---\n[Chunk ID:", 1)[0].strip()
        if body:
            # Decode can replace the final partial character if a token cuts its UTF-8 bytes.
            body = body.rstrip("\ufffd").rstrip()
            assert body and original.lstrip().startswith(body), "The evidence body is not verbatim"
            included += 1
            characters += len(body)
    return {"passages": included, "characters": characters}


def prepare(dataset, folder, *, smoke_only):
    protected = archive_hashes()
    panel_path, _, relation_dir = assets(dataset)
    panel = read_json(panel_path)
    previous = read_json(HISTORY / dataset / "prepared.json")
    archived = previous["rows"]
    assert len(panel) == len(archived) == 100
    assert [question(item) for item in panel] == [row["question"] for row in archived]
    starved = [i for i, row in enumerate(archived) if factual_text(row["prompt"]) == "(none)"]
    control = next(i for i in range(100) if i not in starved)
    smoke_ids = sorted(starved[:3] + [control])
    assert len(smoke_ids) == 4
    if not smoke_only:
        smoke = read_json(folder / "smoke.json")
        assert smoke["protected"] == protected

    corpus = Corpus(dataset)
    corpus.warm_dense()
    pairs = [pair for group in load_relations(corpus).values() for pair in group]
    assert len(pairs) == read_json(relation_dir / "manifest.json")["supported_relations"]
    runner = TreeRun(pairs)
    forest = runner.forest
    assert forest.describe() == previous["index"]
    assert forest.names == read_json(HISTORY / dataset / "entities.json")
    with np.load(HISTORY / dataset / "forest.npz") as stored:
        for key, attribute in FOREST_ARRAYS.items():
            assert np.array_equal(stored[key], getattr(forest, attribute)), (dataset, key)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    model = get_model()
    builder = PromptBuilder()

    def measure(i):
        item, old = panel[i], archived[i]
        query = question(item)
        reference = item.get("answer", item.get("expected_answer"))
        assert old["question_index"] == i and old["expected_answer"] == reference
        scope = scope_of(item, dataset)
        start = time.perf_counter()
        vector = model.encode([query], normalize_embeddings=True)[0]
        encoded = time.perf_counter()
        evidence = corpus.raw_evidence(corpus.dense_ids(vector, scope))
        dense = time.perf_counter()
        contexts, counters = runner.contexts(query)
        relation_chars = len("\n---\n".join(contexts))
        searched = time.perf_counter()
        evidence.sections["Logical Relations and Abstracts"].extend(contexts)
        attached = time.perf_counter()
        timings, prompts, used = {}, {}, {}
        reserves = (0, FACTUAL_RESERVE) if i % 2 == 0 else (FACTUAL_RESERVE, 0)
        for reserve in reserves:
            started = time.perf_counter()
            prompts[reserve], used[reserve] = builder.build(query, evidence, factual_reserve=reserve)
            timings[reserve] = time.perf_counter() - started + attached - searched

        assert evidence.sources == old["retrieved_sources"], (dataset, i, "retrieved passages changed")
        assert relation_chars == old["relation_text_chars"]
        assert sha(prompts[0]) == old["prompt_sha256"] and used[0] == old["context_tokens"], (dataset, i)
        assert used[FACTUAL_RESERVE] <= builder.max_context_tokens
        raw = evidence.sections["Factual Evidence"]
        before = factual_diagnostics(prompts[0], raw)
        after = factual_diagnostics(prompts[FACTUAL_RESERVE], raw)
        assert len(raw) == after["passages"] == 3, (dataset, i, after)
        prompt = prompts[FACTUAL_RESERVE]
        upstream = searched - start
        return {"task_id": f"{dataset}:{VERSION}:{i}", "dataset": dataset, "method": VERSION,
                "question_index": i, "question": query, "expected_answer": reference,
                "prompt": prompt, "prompt_sha256": sha(prompt), "old_prompt_sha256": old["prompt_sha256"],
                "retrieved_sources": evidence.sources, "retrieval_diagnostics": counters,
                "context_tokens": used[FACTUAL_RESERVE], "old_context_tokens": used[0],
                "prompt_evidence_before": before, "prompt_evidence_after": after,
                "encode_s": encoded - start, "dense_s": dense - encoded, "zip_stage_s": searched - dense,
                "before_prompt_s": timings[0], "prompt_s": timings[FACTUAL_RESERVE],
                "before_retrieval_time": upstream + timings[0],
                "retrieval_time": upstream + timings[FACTUAL_RESERVE]}

    measure(smoke_ids[0])
    if smoke_only:
        rows = [measure(i) for i in smoke_ids]
        repaired = sum(row["prompt_evidence_before"]["passages"] == 0 for row in rows)
        assert repaired == 3
        verify_history(protected)
        write_json(folder / "smoke.json", {"index": previous["index"], "protected": protected,
                                          "samples": rows})
        print(dataset, "smoke passed", [(r["question_index"], r["prompt_evidence_before"]["passages"],
                                        r["prompt_evidence_after"]["passages"]) for r in rows], flush=True)
        return

    smoke_prompts = {row["question_index"]: row["prompt_sha256"] for row in smoke["samples"]}
    rows = []
    for i in range(100):
        row = measure(i)
        if i in smoke_prompts:
            assert row["prompt_sha256"] == smoke_prompts[i]
        rows.append(row)
        if len(rows) % 10 == 0:
            print(dataset, "formal paired retrieval", len(rows), flush=True)
    verify_history(protected)
    write_json(folder / "prepared.json", {"index": previous["index"], "protected": protected, "rows": rows})


def evaluate(dataset, folder, workers):
    from dotenv import load_dotenv
    from benchmark.evaluate_all_methods import evaluate_single_file

    prepared_path = folder / "prepared.json"
    prepared = read_json(prepared_path)
    verify_history(prepared["protected"])
    rows = prepared["rows"]
    assert [row["question_index"] for row in rows] == list(range(100))
    load_dotenv(ROOT / ".env")
    api = SharedAPI()
    assert api.model == MODEL and urlsplit(api.base).hostname == "maas.tatucloud.com"
    identity_path = folder / "identity.json"
    identity = {"version": VERSION, "model": MODEL, "temperature": 0, "prepared_sha256": digest(prepared_path)}
    if identity_path.exists():
        assert read_json(identity_path) == identity
    write_json(identity_path, identity)
    answers = generate(api, rows, folder, workers=workers)
    predictions = []
    for row in rows:
        response = answers[row["task_id"]]
        assert sha(row["prompt"]) == row["prompt_sha256"] == response["prompt_sha256"]
        common_time = sum(row[key] for key in ("encode_s", "dense_s", "zip_stage_s"))
        assert math.isclose(row["before_retrieval_time"], common_time + row["before_prompt_s"], abs_tol=1e-8)
        assert math.isclose(row["retrieval_time"], common_time + row["prompt_s"], abs_tol=1e-8)
        predictions.append({key: value for key, value in row.items() if key != "prompt"} | response |
                           {"time": row["retrieval_time"] + response["generation_time"]})
    path = folder / "predictions.json"
    write_json(path, predictions)
    score = evaluate_single_file(str(path), f"{dataset} Tree RAG with factual token reserve")
    old = read_json(HISTORY / dataset / "report.json")
    assert old["model"] == api.model and old["samples"] == score["samples"] == len(answers) == 100
    assert all(math.isfinite(score[key]) for key in QUALITY)
    new_metrics = {name: score[name] for name in QUALITY}
    before, after = "prompt_evidence_before", "prompt_evidence_after"
    verify_history(prepared["protected"])
    report = {
        "dataset": dataset, "samples": len(answers), "model": api.model,
        "index": prepared["index"], "factual_token_reserve": FACTUAL_RESERVE,
        "metrics_before": old["metrics"], "metrics_after": new_metrics,
        "metric_deltas": {name: new_metrics[name] - old["metrics"][name] for name in QUALITY},
        "questions_without_raw_evidence_before": sum(not row[before]["passages"] for row in rows),
        "questions_without_raw_evidence_after": sum(not row[after]["passages"] for row in rows),
        "questions_with_all_three_raw_passages_before": sum(row[before]["passages"] == 3 for row in rows),
        "questions_with_all_three_raw_passages_after": sum(row[after]["passages"] == 3 for row in rows),
        "changed_prompt_count": sum(row["old_prompt_sha256"] != row["prompt_sha256"] for row in rows),
        "historical_table_timing_s": old["zip_stage"], "historical_complete_retrieval_s": old["complete_retrieval"],
        "paired_table_timing_s": distribution([row["zip_stage_s"] for row in rows]),
        "paired_complete_before_s": distribution([row["before_retrieval_time"] for row in rows]),
        "paired_complete_after_s": distribution([row["retrieval_time"] for row in rows]),
        "paired_prompt_delta_s": distribution([row["prompt_s"] - row["before_prompt_s"] for row in rows]),
        "protected_files_verified": len(prepared["protected"]),
    }
    write_json(folder / "report.json", report)
    print(dataset, "evaluation complete", new_metrics, flush=True)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "prepare", "evaluate"))
    parser.add_argument("datasets", choices=DATASETS, nargs="+")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for dataset in args.datasets:
        folder = OUT / dataset
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.lock").open("a") as lock, threadpool_limits(1):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == "evaluate":
                evaluate(dataset, folder, args.workers)
            else:
                prepare(dataset, folder, smoke_only=args.stage == "smoke")


if __name__ == "__main__":
    main()
