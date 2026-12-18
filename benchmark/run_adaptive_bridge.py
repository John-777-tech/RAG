"""Run an isolated API smoke test, then the adaptive Bridge-RAG experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/matplotlib"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["BRIDGE_ADAPTIVE_WINDOW"] = "1"
os.environ["BRIDGE_ADAPTIVE_TRAVERSAL"] = "1"
os.environ["BRIDGE_STRICT_LLM"] = "1"
os.environ["BRIDGE_FOREST_POLICY"] = "weighted-context-v4"
os.environ["BRIDGE_CONTEXTUAL_FINGERPRINTS"] = "1"
os.environ["BRIDGE_STRICT_PROVENANCE"] = "1"
os.environ["BRIDGE_SEMANTIC_MIN_KEEP"] = "0"
os.environ["BRIDGE_ANSWER_FORMAT"] = "short-reference-v1"

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from benchmark.run_optimized_bridge_paper import DATASETS, preflight, select_examples
from benchmark.run_benchmark import BenchmarkRunner
from benchmark.evaluate_all_methods import evaluate_single_file
from rag_base.build_index import collect_chunks_from_file
from rag_base.bridge_enhancements import BRIDGE_INDEX_VERSION, BRIDGE_QUERY_VERSION, BridgeConfig
from rag_base.semantic_index import file_hash
from rag_base.bridge_retrieval import clear_bridge_retrieval_caches

RUN_ROOT = ROOT / "work/v4_run"
RESULT_ROOT = ROOT / "benchmark/results/bridge_v4"
OLD_RESULTS = ROOT.parents[1] / "CFT-RAG-2025/benchmark/results"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def baseline_hashes() -> dict:
    return {
        str(path.relative_to(OLD_RESULTS)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(OLD_RESULTS.rglob("*.json"))
    }


def protect_baselines() -> dict:
    path = RUN_ROOT / "baseline_hashes.json"
    current = baseline_hashes()
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != current:
            raise RuntimeError("Legacy baseline/result fingerprints changed")
    else:
        write_json(path, current)
    return current


def ensure_medqa_source_metadata() -> None:
    """Restore textbook boundaries without changing the prepared chunk order."""
    source_root = ROOT / "datasets/unified/Med_data_clean/textbooks/en"
    chunks_path = ROOT / "extracted_data/medqa_textbook/medqa_chunks.txt"
    metadata_path = chunks_path.with_name("medqa_chunks_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("file_chunks_map"):
        return
    chunks = collect_chunks_from_file(str(chunks_path))
    mapping = {}
    for folder, _, names in os.walk(source_root):
        for name in names:
            path = Path(folder) / name
            if path.suffix == ".txt":
                mapping[str(path.relative_to(source_root))] = collect_chunks_from_file(str(path))
    flattened = [chunk for values in mapping.values() for chunk in values]
    if flattened != chunks:
        raise RuntimeError("Textbook chunk order differs from prepared corpus")
    metadata.update(file_chunks_map=mapping, original_dir=str(source_root))
    write_json(metadata_path, metadata)
    print(f"Validated source boundaries for {len(mapping)} textbooks", flush=True)


def smoke_source(dataset: str, examples: list[dict]) -> Path:
    config = DATASETS[dataset]
    source = config.get("data_source", ROOT / "extracted_data/lcr_chunks.txt")
    metadata_path = Path(source).with_name(Path(source).stem + "_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mapping = {key: value for key, value in metadata["file_chunks_map"].items() if not key.startswith("__")}
    if dataset == "aalcr":
        folders = {f"{row['document_category']}/{row['document_set_id']}" for row in examples}
        mapping = {key: value for key, value in mapping.items() if str(Path(key).parent) in folders}
    else:
        terms = set(re.findall(r"[a-z]{4,}", " ".join(row.get("question", row.get("prompt", "")) for row in examples).lower()))
        terms -= {"which", "with", "that", "this", "following", "patient", "year", "most", "would", "likely"}
        ranked = sorted(mapping, key=lambda key: sum(len(terms.intersection(re.findall(r"[a-z]{4,}", chunk.lower()))) for chunk in mapping[key]), reverse=True)
        mapping = {key: mapping[key] for key in ranked[:2]}
    selected = {}
    for key, chunks in mapping.items():
        terms = set(re.findall(r"[a-z]{4,}", " ".join(row.get("question", row.get("prompt", "")) for row in examples).lower()))
        scores = [len(terms.intersection(re.findall(r"[a-z]{4,}", chunk.lower()))) for chunk in chunks]
        center = max(range(len(chunks)), key=lambda i: scores[i])
        start = max(0, min(center - 12, len(chunks) - 24))
        selected[key] = chunks[start:start + 24]
    destination = RUN_ROOT / "smoke_inputs" / f"{dataset}_chunks.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    flattened = [chunk for chunks in selected.values() for chunk in chunks]
    destination.write_text("\n\n".join(f"# Chunk {i}\n{chunk}" for i, chunk in enumerate(flattened)) + "\n", encoding="utf-8")
    write_json(destination.with_name(destination.stem + "_metadata.json"), {
        "file_chunks_map": selected, "original_dir": metadata.get("original_dir"),
        "total_chunks": len(flattened),
    })
    print(f"Smoke {dataset}: {len(flattened)} chunks from {len(selected)} source files", flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "full"], required=True)
    parser.add_argument("--datasets", nargs="+", choices=["aalcr", "medqa"], default=["aalcr", "medqa"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--index-workers", type=int, default=16)
    parser.add_argument("--smoke-samples", type=int, default=4)
    args = parser.parse_args()
    os.chdir(ROOT)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["BRIDGE_MAX_DEPTH"] = str(args.max_depth)
    os.environ["BRIDGE_INDEX_WORKERS"] = str(args.index_workers)
    os.environ["BRIDGE_SUMMARY_CACHE_DIR"] = str(RUN_ROOT / "summary_cache")
    preflight(args.datasets)
    original_hashes = protect_baselines()
    ensure_medqa_source_metadata()
    runtime_config = asdict(BridgeConfig.from_env())

    if args.stage == "full":
        smoke_report = json.loads((RUN_ROOT / "smoke_report.json").read_text(encoding="utf-8"))
        if not smoke_report.get("passed") or smoke_report.get("model") != os.environ["MODEL_NAME"] or smoke_report.get("internal_summary_policy") != "entity-weighted-180-v2" or smoke_report.get("query_version") != BRIDGE_QUERY_VERSION:
            raise RuntimeError("A passing smoke test for the configured model is required")
        if smoke_report.get("bridge_config") != runtime_config or {d["dataset"] for d in smoke_report.get("datasets", [])} != set(args.datasets):
            raise RuntimeError("Smoke test must cover the same datasets and configuration")

    identity = hashlib.sha256((os.environ["BASE_URL"] + os.environ["MODEL_NAME"] + BRIDGE_INDEX_VERSION).encode()).hexdigest()[:10]
    report_path = RUN_ROOT / ("smoke_report.json" if args.stage == "smoke" else "full_report.json")
    report = {
        "stage": args.stage, "passed": False, "started_at": datetime.now(timezone.utc).isoformat(),
        "smoke_scope": "Functional validation on query-keyword-selected source excerpts, without gold-answer selection; not a representative benchmark estimate" if args.stage == "smoke" else None,
        "pid": os.getpid(),
        "model": os.environ["MODEL_NAME"], "endpoint_host": urlsplit(os.environ["BASE_URL"]).hostname,
        "index_version": BRIDGE_INDEX_VERSION, "adaptive_traversal": True,
        "bridge_config": runtime_config,
        "query_version": BRIDGE_QUERY_VERSION,
        "internal_summary_policy": "entity-weighted-180-v2",
        "answer_format": "short-reference-v1",
        "fingerprint_policy": "entity-local-window-v1",
        "importance_policy": "tfidf-position-product-v1",
        "strict_provenance": True,
        "candidate_chunk_budget": 2048,
        "run_root": str(RUN_ROOT),
        "protocol_note": "Same AA100/MedQA1000 seed42 cohort as prior Ours; concise answer contract and bounded factual retrieval changed explicitly. Published baselines use different model/hardware and are not controlled comparisons.",
        "summary_thinking": "disabled" if "deepseek" in os.environ["MODEL_NAME"].casefold() else "default",
        "answer_thinking": "provider_default", "answer_max_tokens_initial": 8192,
        "answer_max_tokens_retry_limit": 32768,
        "depth_limit": args.max_depth, "seed": args.seed,
        "query_workers": args.workers, "index_workers": args.index_workers,
        "summary_api_rpm": int(os.getenv("BRIDGE_API_RPM", "540")),
        "datasets": [],
    }
    write_json(report_path, report)
    summary_path = RESULT_ROOT / "optimized_bridge_metrics.json"
    summary = {"metadata": report, "results": []}
    if args.stage == "full" and summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("metadata", {}).get("model") == report["model"] and previous.get("metadata", {}).get("query_version") == BRIDGE_QUERY_VERSION:
            summary["results"] = previous.get("results", [])
    for name in args.datasets:
        examples = select_examples(name, args.seed)
        if args.stage == "smoke":
            examples = examples[:args.smoke_samples]
        write_json(RUN_ROOT / f"{args.stage}_{name}_sample_manifest.json", examples)
        config = DATASETS[name]
        source = smoke_source(name, examples) if args.stage == "smoke" else config.get("data_source", ROOT / "extracted_data/lcr_chunks.txt")
        source_path = Path(source)
        source_identity = hashlib.sha256((file_hash(source_path) + file_hash(source_path.with_name(source_path.stem + "_metadata.json")) + json.dumps(runtime_config, sort_keys=True)).encode()).hexdigest()[:10]
        key = f"{name}_{args.stage}_{identity}_{source_identity}"
        # Reuse only unchanged raw embeddings/group boundaries, never old summaries.
        os.environ.pop("BRIDGE_REUSE_VECTOR_KEY", None)
        previous_key = f"{name}_full_6f73d7fb21_bridge-rag-v2-adaptive-3"
        if args.stage == "full" and (ROOT / "vec_db_cache" / f"{previous_key}.db").is_dir():
            os.environ["BRIDGE_REUSE_VECTOR_KEY"] = previous_key
        output = RESULT_ROOT / f"{name}_{args.stage}_adaptive_{len(examples)}_{BRIDGE_QUERY_VERSION}.json"
        clear_bridge_retrieval_caches()
        started = time.perf_counter()
        runner = BenchmarkRunner(
            vec_db_key=key,
            entities_file_name=config["entities"],
            search_method=7,
            max_hierarchy_depth=args.max_depth,
            chunks_per_node=5,
            data_source_override=str(source),
        )
        # Retain AALCR routing semantics while using a unique optimized cache key.
        if name == "aalcr":
            runner.vec_db_key = "aalcr"
        index_seconds = time.perf_counter() - started
        answer_budget = 8192
        if args.stage == "full" and output.exists():
            prior_rows = json.loads(output.read_text(encoding="utf-8"))
            if any("token limit" in str(row.get("error", "")) for row in prior_rows):
                answer_budget = 16384
        for attempt in range(3):
            os.environ["BRIDGE_ANSWER_MAX_TOKENS"] = str(answer_budget)
            rows = runner.run_dataset(
                examples, checkpoint_path=str(output),
                resume=args.stage != "smoke" or attempt > 0,
                max_workers=args.workers,
            )
            for row in rows:
                row.setdefault("generation_max_tokens", 8192)
            runner.save_results(rows, str(output))
            failed = [row for row in rows if row.get("error") or not row.get("answer", "").strip()]
            if not failed and len(rows) == len(examples):
                break
            if any("token limit" in str(row.get("error", "")) for row in failed):
                answer_budget = min(answer_budget * 2, 32768)
            print(f"Retrying only {len(failed)} incomplete queries; token budget={answer_budget}", flush=True)
        else:
            raise RuntimeError(f"{name}: incomplete query results after retries")
        diagnostics = [row.get("bridge_diagnostics") or {} for row in rows]
        if any(not row.get("retrieved_chunk_count") for row in diagnostics):
            raise RuntimeError(f"{name}: empty evidence in at least one smoke/formal query")
        for diagnostic in diagnostics:
            if diagnostic.get("candidate_chunk_count", 0) > 2048:
                raise RuntimeError("Factual evidence budget exceeded")
            if not diagnostic.get("retrieval_context_hash") or not diagnostic.get("retrieved_sources"):
                raise RuntimeError("Missing context/provenance trace")
            if max(diagnostic.get("actual_up_depth", 0), diagnostic.get("actual_down_depth", 0)) > args.max_depth:
                raise RuntimeError("Traversal exceeded configured cap")
        metrics = evaluate_single_file(str(output), "Bridge RAG (Adaptive)", skip_bertscore=False)
        required = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore", "平均检索时间(秒)"]
        if metrics is None or any(metrics.get(metric) is None for metric in required):
            raise RuntimeError(f"{name}: missing evaluation metrics")
        write_json(output.with_name(output.stem + "_evaluation.json"), metrics)
        dataset_report = {
            "dataset": name, "samples": len(rows), "index_seconds": index_seconds,
            "trees": len(runner.abstract_forest),
            "tree_root_level_counts": dict(Counter(tree.get_root().get_level() for tree in runner.abstract_forest)),
            "abstract_nodes": sum(len(tree.get_all_nodes()) for tree in runner.abstract_forest),
            "intent_counts": dict(Counter(row.get("intent") for row in diagnostics)),
            "actual_depth_counts": dict(Counter(f"{row.get('actual_up_depth', 0)}/{row.get('actual_down_depth', 0)}" for row in diagnostics)),
            "candidate_chunk_counts": sorted(row.get("candidate_chunk_count", 0) for row in diagnostics),
            "context_index": str(Path(os.environ["BRIDGE_CONTEXT_INDEX_PATH"]).relative_to(ROOT)),
            "context_index_report": json.loads(Path(os.environ["BRIDGE_CONTEXT_INDEX_PATH"]).with_suffix(".report.json").read_text()),
            "metrics": metrics,
        }
        if args.stage == "smoke":
            # A paired format diagnostic changes only the answer contract, not retrieval.
            os.environ["BRIDGE_ANSWER_FORMAT"] = "legacy"
            control_path = output.with_name(output.stem + "_format_control.json")
            control = runner.run_dataset(examples, checkpoint_path=str(control_path), resume=False, max_workers=args.workers)
            runner.save_results(control, str(control_path))
            os.environ["BRIDGE_ANSWER_FORMAT"] = "short-reference-v1"
            if any(row.get("error") for row in control):
                raise RuntimeError("Answer-format control failed")
            left = {str(row["question"]): row["bridge_diagnostics"]["retrieval_context_hash"] for row in rows}
            right = {str(row["question"]): row["bridge_diagnostics"]["retrieval_context_hash"] for row in control}
            if left != right:
                raise RuntimeError("Paired format diagnostic retrieved different evidence")
            dataset_report["format_control"] = {"identical_retrieval": True, "samples": len(control),
                "metrics": evaluate_single_file(str(control_path), "Bridge RAG v4 (legacy answer contract)", skip_bertscore=False)}
        report["datasets"].append(dataset_report)
        write_json(report_path, report)
        if args.stage == "full":
            summary["results"] = [row for row in summary["results"] if row["dataset"] != name]
            summary["results"].append({"dataset": name, "mode": "adaptive", "prediction_file": str(output.relative_to(ROOT)), **metrics})
            write_json(summary_path, summary)
        del runner
        clear_bridge_retrieval_caches()
    if original_hashes != baseline_hashes():
        raise RuntimeError("Legacy result files changed during run")
    report["passed"] = True
    report["baseline_files_verified"] = len(original_hashes)
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_json(report_path, report)
    if args.stage == "full":
        write_json(summary_path, summary)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
