#!/usr/bin/env python
"""Prepare the exact MedQA/AA-LCR inputs used by the paper experiment.

This stage is intentionally model-free.  It converts the official AA-LCR CSV,
validates document-set routing, and extracts entity vocabularies from the
already chunked corpora.  It never reads or writes baseline result files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.extract_entities_and_chunks import build_entities_file_from_dataset
from benchmark.extract_entity_shards import extract_entity_list_sharded
from rag_base.build_index import collect_chunks_from_file


def validate_entity_list(path: Path) -> int:
    entities = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(entities) != len(set(entities)):
        raise ValueError(f"Entity list contains duplicate lookup keys: {path}")
    invalid = [entity for entity in entities if not entity.isprintable()]
    if invalid:
        raise ValueError(f"Entity list contains control characters: {path}")
    return len(entities)


def convert_aalcr_csv(csv_path: Path, output_path: Path, text_root: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 100:
        raise ValueError(f"AA-LCR must contain 100 questions, found {len(rows)}")

    converted = []
    missing_sets = []
    for row in rows:
        category = row["document_category"].strip()
        document_set_id = row["document_set_id"].strip()
        question = row["question"].strip()
        answer = row["answer"].strip()
        document_set = text_root / category / document_set_id
        if not document_set.is_dir():
            missing_sets.append(str(document_set.relative_to(text_root)))
        converted.append(
            {
                "prompt": question,
                "question": question,
                "answer": answer,
                "expected_answer": answer,
                "document_category": category,
                "document_set_id": document_set_id,
                "question_id": row.get("question_id", "").strip(),
                "data_source_filenames": row.get("data_source_filenames", "").strip(),
                "input_tokens": int(row["input_tokens"]) if row.get("input_tokens") else None,
            }
        )
    if missing_sets:
        raise FileNotFoundError(f"Missing AA-LCR document sets: {sorted(set(missing_sets))}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8")
    return converted


def ensure_entity_list(chunks_path: Path, output_stem: str, force: bool = False) -> Path:
    output_path = ROOT / "extracted_data" / f"{output_stem}_entities.csv"
    list_path = ROOT / "extracted_data" / f"{output_stem}_entities_list.txt"
    if list_path.exists() and not force:
        validate_entity_list(list_path)
        return list_path
    shard_count = int(os.getenv("ENTITY_SHARDS", "1"))
    if output_stem == "medqa_textbook" and shard_count > 1:
        extract_entity_list_sharded(chunks_path, list_path, shard_count=shard_count)
        validate_entity_list(list_path)
        return list_path
    chunks = collect_chunks_from_file(str(chunks_path))
    generated = build_entities_file_from_dataset(
        str(chunks_path),
        str(output_path),
        dataset_type="aa_lcr" if output_stem == "aalcr" else "medqa",
        max_samples=None,
        chunks=chunks,
    )
    if not generated or not list_path.exists():
        raise RuntimeError(f"Entity extraction did not create {list_path}")
    validate_entity_list(list_path)
    return list_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-entities", action="store_true")
    parser.add_argument(
        "--datasets", nargs="+", choices=["aalcr", "medqa"],
        default=["aalcr", "medqa"],
    )
    args = parser.parse_args()

    csv_path = ROOT / "datasets/unified/lcr/AA-LCR_Dataset.csv"
    text_root = ROOT / "datasets/unified/lcr"
    aalcr_output = ROOT / "datasets/processed/aalcr_questions.json"
    aalcr = convert_aalcr_csv(csv_path, aalcr_output, text_root)

    medqa_path = ROOT / "datasets/processed/medqa.json"
    medqa = json.loads(medqa_path.read_text(encoding="utf-8"))
    if len(medqa) < 1000:
        raise ValueError(f"MedQA needs at least 1,000 questions, found {len(medqa)}")

    report = {"aalcr_questions": len(aalcr), "medqa_questions": len(medqa)}
    if "aalcr" in args.datasets:
        aalcr_entities = ensure_entity_list(
            ROOT / "extracted_data/lcr_chunks.txt", "aalcr", args.force_entities
        )
        report["aalcr_entities"] = validate_entity_list(aalcr_entities)
    if "medqa" in args.datasets:
        medqa_entities = ensure_entity_list(
            ROOT / "extracted_data/medqa_textbook/medqa_chunks.txt",
            "medqa_textbook",
            args.force_entities,
        )
        report["medqa_entities"] = validate_entity_list(medqa_entities)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
