#!/usr/bin/env python
"""Run only optimized Bridge-RAG rows for the paper's main table."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/matplotlib"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from benchmark.evaluate_all_methods import evaluate_single_file
from benchmark.run_benchmark import BenchmarkRunner, load_json_dataset
from rag_base.bridge_enhancements import BRIDGE_INDEX_VERSION
from trag_tree import hash as cuckoo_hash

RESULTS = ROOT / "benchmark/results/optimized_bridge_paper"

DATASETS = {
    "aalcr": {
        "path": ROOT / "datasets/processed/aalcr_questions.json",
        "count": 100,
        "vec_db_key": "aalcr",
        "entities": "extracted_data/aalcr_entities_list",
    },
    "medqa": {
        "path": ROOT / "datasets/processed/medqa.json",
        "count": 1000,
        "vec_db_key": "medqa_textbooks",
        "entities": "extracted_data/medqa_textbook_entities_list",
        "data_source": ROOT / "extracted_data/medqa_textbook/medqa_chunks.txt",
    },
}


def preflight(selected: list[str]) -> None:
    missing_env = [
        name for name in ("BASE_URL", "MODEL_NAME") if not os.getenv(name)
    ]
    if not (os.getenv("ARK_API_KEY") or os.getenv("OPENAI_API_KEY")):
        missing_env.append("ARK_API_KEY or OPENAI_API_KEY")
    if missing_env:
        raise RuntimeError("Missing model configuration: " + ", ".join(missing_env))
    if cuckoo_hash.cuckoo_filter_module is None:
        raise RuntimeError("Cuckoo extension is not compiled")
    for name in selected:
        config = DATASETS[name]
        for path in (
            config["path"],
            ROOT / f"{config['entities']}.txt",
            config.get("data_source", ROOT / "extracted_data/lcr_chunks.txt"),
        ):
            if not path.exists():
                raise FileNotFoundError(path)


def select_examples(name: str, seed: int) -> list[dict]:
    config = DATASETS[name]
    data = load_json_dataset(str(config["path"]))
    count = config["count"]
    if len(data) < count:
        raise ValueError(f"{name} has {len(data)} examples, needs {count}")
    if len(data) == count:
        return data
    indices = sorted(random.Random(seed).sample(range(len(data)), count))
    return [data[index] for index in indices]


def save_summary(rows: list[dict], metadata: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "optimized_bridge_metrics.json"
    path.write_text(
        json.dumps({"metadata": metadata, "results": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["aalcr", "medqa"])
    parser.add_argument("--depths", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--skip-bertscore", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    os.environ.setdefault("BRIDGE_ADAPTIVE_WINDOW", "1")
    os.environ.setdefault("BRIDGE_ADAPTIVE_TRAVERSAL", "1")
    os.environ.setdefault("BRIDGE_CHUNKS_PER_ABSTRACT", "5")
    os.environ.setdefault("BRIDGE_MAX_DEPTH", "3")
    os.environ.setdefault("BRIDGE_STRICT_LLM", "1")
    preflight(args.datasets)

    RESULTS.mkdir(parents=True, exist_ok=True)
    selected = {name: select_examples(name, args.seed) for name in args.datasets}
    manifest = {
        name: [row.get("question", row.get("prompt", "")) for row in rows]
        for name, rows in selected.items()
    }
    (RESULTS / "sample_manifest.json").write_text(
        json.dumps({"seed": args.seed, "samples": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "index_version": BRIDGE_INDEX_VERSION,
        "model_name": os.environ["MODEL_NAME"],
        "base_url": os.environ["BASE_URL"],
        "seed": args.seed,
        "adaptive_window": os.environ["BRIDGE_ADAPTIVE_WINDOW"],
        "adaptive_traversal": os.environ["BRIDGE_ADAPTIVE_TRAVERSAL"],
        "max_workers": args.max_workers,
    }
    summary_rows = []
    summary_path = save_summary(summary_rows, metadata)

    for dataset_name in args.datasets:
        config = DATASETS[dataset_name]
        for depth in args.depths:
            output = RESULTS / f"{dataset_name}_bridge_optimized_depth{depth}_{config['count']}.json"
            runner = BenchmarkRunner(
                vec_db_key=config["vec_db_key"],
                entities_file_name=config["entities"],
                search_method=7,
                max_hierarchy_depth=depth,
                chunks_per_node=5,
                data_source_override=str(config.get("data_source")) if config.get("data_source") else None,
            )
            run_results = runner.run_dataset(
                selected[dataset_name],
                checkpoint_path=str(output),
                resume=True,
                max_workers=args.max_workers,
            )
            runner.save_results(run_results, str(output))
            errors = [row for row in run_results if row.get("error")]
            if errors or len(run_results) != config["count"]:
                raise RuntimeError(
                    f"{dataset_name} depth={depth}: expected {config['count']} successful rows, "
                    f"got {len(run_results)} rows and {len(errors)} errors"
                )
            metrics = evaluate_single_file(
                str(output),
                f"Bridge RAG (Depth={depth})",
                skip_bertscore=args.skip_bertscore,
            )
            if metrics is None:
                raise RuntimeError(f"Evaluation failed for {output}")
            eval_path = output.with_name(output.stem + "_evaluation.json")
            eval_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            summary_rows.append({"dataset": dataset_name, "depth": depth, **metrics})
            summary_path = save_summary(summary_rows, metadata)
            print(f"Updated {summary_path}")


if __name__ == "__main__":
    main()
