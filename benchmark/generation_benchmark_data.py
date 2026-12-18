"""Prepare disjoint train-only retrieval corpora and fixed native generation panels."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "work/generation_benchmarks_100"
DATASETS = ("aeslc", "dart")
SEED = 42
TEST_COUNT = 100
CORPUS_COUNT = 1000
SHARD_SIZE = 40
AESLC_REVISION = "2305f2e63b68056f9b9037a3805c8c196e0d5581"


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_split(dataset, split):
    if dataset == "aeslc":
        import pyarrow.parquet as pq

        path = (Path.home() / ".cache/huggingface/hub/datasets--Yale-LILY--aeslc/snapshots"
                / AESLC_REVISION / "data" / f"{split}-00000-of-00001.parquet")
        return path, pq.read_table(path, columns=["email_body", "subject_line"]).to_pylist()
    path = RUN / "datasets/dart-v1.1.1" / f"dart-v1.1.1-full-{split}.json"
    return path, json.loads(path.read_text())


def cleaned(value):
    return unicodedata.normalize("NFKC", str(value)).casefold().split()


def native_examples(dataset, items, split):
    examples = []
    for i, item in enumerate(items):
        if dataset == "aeslc":
            source = (item["email_body"] or "").strip()
            references = [(item["subject_line"] or "").strip()]
            key = " ".join(cleaned(source))
            triples = []
            domain = references[0].casefold()
        else:
            triples = [[str(value).strip() for value in triple] for triple in item["tripleset"]]
            source = "\n".join(" | ".join(triple) for triple in triples)
            references = [row["text"].strip() for row in item["annotations"] if row.get("text", "").strip()]
            key = json.dumps(sorted([" ".join(cleaned(value)) for value in triple] for triple in triples))
            domain = str(item["annotations"][0].get("source", "") or "") if item["annotations"] else ""
        if source and references and references[0]:
            examples.append({"id": f"{dataset}:{split}:{i}", "input": source, "answer": references[0],
                             "reference_count": len(references), "domain": domain, "triples": triples,
                             "input_sha256": sha256(key.encode()).hexdigest()})
    return examples


def build_data(dataset):
    from benchmark.same_api_common import read_json, write_json

    target = RUN / dataset
    report = target / "dataset_manifest.json"
    if report.exists():
        manifest = read_json(report)
        for name, hashed in manifest["files"].items():
            if digest(target / name) != hashed:
                raise RuntimeError(f"Prepared dataset artifact changed: {dataset}/{name}")
        return manifest
    train_path, train_data = read_split(dataset, "train")
    test_path, test_data = read_split(dataset, "test")
    train = native_examples(dataset, train_data, "train")
    test = native_examples(dataset, test_data, "test")
    test_keys = {row["input_sha256"] for row in test}
    train_unique = {}
    for row in train:
        if row["input_sha256"] not in test_keys:
            train_unique.setdefault(row["input_sha256"], row)
    test_unique = {row["input_sha256"]: row for row in reversed(test)}
    panel = Random(SEED).sample(list(test_unique.values()), TEST_COUNT)
    corpus = Random(SEED).sample(list(train_unique.values()), CORPUS_COUNT)
    corpus.sort(key=lambda row: (row["domain"], row["id"]))
    assert not ({row["input_sha256"] for row in corpus} & test_keys)
    shards = defaultdict(list)
    source_rows = []
    for i, row in enumerate(corpus):
        file = f"train/{dataset}/shard_{i // SHARD_SIZE:03d}.txt"
        source = f"Training input:\n{row['input']}\nTraining reference:\n{row['answer']}"
        shards[file].append(source)
        source_rows.append({"source": file, "text": source})
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "corpus.json", source_rows)
    write_json(target / "corpus_metadata.json", {"file_chunks_map": dict(shards)})
    write_json(target / "train_examples.json", corpus)
    write_json(target / "test_panel.json", panel)
    manifest = {
        "dataset": dataset, "seed": SEED, "test_count": len(panel),
        "corpus_count": len(corpus), "shard_size": SHARD_SIZE,
        "official_rows": {"train": len(train_data), "test": len(test_data)},
        "raw_sha256": {"train": digest(train_path), "test": digest(test_path)},
        "reference_policy": "original subject" if dataset == "aeslc" else "first official annotation",
        "train_disjoint_from_entire_test_by_normalized_input": True,
        "files": {name: digest(target / name) for name in
                  ("corpus.json", "corpus_metadata.json", "train_examples.json", "test_panel.json")},
    }
    write_json(report, manifest)
    return manifest
