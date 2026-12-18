#!/usr/bin/env python
"""Extract a large entity vocabulary with independent deterministic shards."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


ENTITY_LABELS = {
    "PERSON", "ORG", "GPE", "LOC", "EVENT", "WORK_OF_ART", "LAW",
    "LANGUAGE", "PRODUCT", "MONEY", "DATE", "TIME", "PERCENT", "PER",
    "MISC",
}


def read_chunks(path: Path) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# Chunk "):
            if current:
                text = "\n".join(current).strip()
                if text:
                    chunks.append(text)
                current = []
        else:
            current.append(line)
    if current:
        text = "\n".join(current).strip()
        if text:
            chunks.append(text)
    return chunks


def normalized_entities(doc) -> set[str]:
    output = set()
    for entity in doc.ents:
        if entity.label_ not in ENTITY_LABELS:
            continue
        printable = "".join(
            character if character.isprintable() else " "
            for character in entity.text
        )
        text = " ".join(printable.split())
        if len(text) > 1:
            output.add(text)
    return output


def run_worker(chunks_path: Path, shard_dir: Path, index: int, count: int) -> Path:
    import spacy

    chunks = read_chunks(chunks_path)
    start = len(chunks) * index // count
    end = len(chunks) * (index + 1) // count
    output = shard_dir / f"shard_{index}_entities_list.txt"
    print(f"[shard {index + 1}/{count}] chunks {start}:{end}", flush=True)
    nlp = spacy.load(
        "en_core_web_sm",
        disable=["tagger", "parser", "attribute_ruler", "lemmatizer"],
    )
    entities = set()
    for processed, doc in enumerate(
        nlp.pipe((chunk[:2000] for chunk in chunks[start:end]), batch_size=128),
        start=1,
    ):
        entities.update(normalized_entities(doc))
        if processed % 5000 == 0:
            print(
                f"[shard {index + 1}/{count}] processed {processed}/{end - start}",
                flush=True,
            )
    output.write_text("\n".join(sorted(entities)) + "\n", encoding="utf-8")
    print(f"[shard {index + 1}/{count}] {len(entities)} unique entities", flush=True)
    return output


def extract_entity_list_sharded(
    chunks_path: Path, output_list: Path, shard_count: int = 4
) -> Path:
    with tempfile.TemporaryDirectory(prefix="bridge_entity_shards_") as temp_dir:
        shard_dir = Path(temp_dir)
        processes = []
        for index in range(shard_count):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--chunks",
                str(chunks_path),
                "--worker-index",
                str(index),
                "--worker-count",
                str(shard_count),
                "--worker-dir",
                str(shard_dir),
            ]
            env = os.environ.copy()
            env["SPACY_N_PROCESS"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            processes.append(subprocess.Popen(command, env=env))
        failures = [process.wait() for process in processes]
        if any(code != 0 for code in failures):
            raise RuntimeError(f"Entity shard extraction failed: {failures}")

        entities = set()
        for index in range(shard_count):
            shard_path = shard_dir / f"shard_{index}_entities_list.txt"
            entities.update(
                line.strip()
                for line in shard_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        output_list.parent.mkdir(parents=True, exist_ok=True)
        output_list.write_text("\n".join(sorted(entities)) + "\n", encoding="utf-8")
    print(f"Merged {len(entities)} unique entities into {output_list}")
    return output_list


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--output-list", type=Path)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--worker-count", type=int)
    parser.add_argument("--worker-dir", type=Path)
    args = parser.parse_args()

    if args.worker_index is not None:
        if args.worker_count is None or args.worker_dir is None:
            parser.error("worker mode requires --worker-count and --worker-dir")
        run_worker(args.chunks, args.worker_dir, args.worker_index, args.worker_count)
    else:
        if args.output_list is None:
            parser.error("parent mode requires --output-list")
        extract_entity_list_sharded(args.chunks, args.output_list, args.shards)


if __name__ == "__main__":
    main()
