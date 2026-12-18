"""Audit a completed v4 experiment without rerunning any baseline or query."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "work/v4_run"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    summary = read(ROOT / "benchmark/results/bridge_v4/optimized_bridge_metrics.json")
    require(summary["metadata"].get("passed"), "Formal experiment is unfinished")
    require(read(RUN / "full_report.json").get("passed"), "Formal report is unfinished")
    old_root = ROOT.parents[1] / "CFT-RAG-2025/benchmark/results"
    expected = read(RUN / "baseline_hashes.json")
    current = {str(p.relative_to(old_root)): digest(p) for p in old_root.rglob("*.json")}
    require(current == expected, "Historical baseline files changed")
    for name, value in read(RUN / "source_hashes.json").items():
        require(digest(ROOT / name) == value, f"Experiment source changed during run: {name}")
    prior_release = []
    project = ROOT.parents[2]
    for source in (project / "work/v4_prior_release").iterdir():
        target = project / "outputs" / source.name
        if source.is_file() and target.is_file():
            require(digest(source) == digest(target), f"Prior release changed: {source.name}")
            prior_release.append(source.name)
    report = {"passed": False, "historical_json_files_unchanged": len(expected),
              "retrieval_timing_scope": "retrieve_bridge_context after initial query embedding; excludes initial embedding, prompt assembly, index load/warmup and answer generation; matches prior adaptive Ours timer",
              "prior_release_files_unchanged": prior_release, "source_hashes_verified": True, "datasets": []}
    for dataset, count, raw_count in [("aalcr", 100, 30106), ("medqa", 1000, 162309)]:
        metrics = next(r for r in summary["results"] if r["dataset"] == dataset)
        rows = read(ROOT / metrics["prediction_file"])
        prior = read(ROOT / f"benchmark/results/optimized_bridge_adaptive/{dataset}_full_adaptive_{count}_vector-score-v2.json")
        cohort = lambda data: sorted((r["question"], json.dumps(r.get("expected_answer"), sort_keys=True)) for r in data)
        require(len(rows) == count and len({r["question"] for r in rows}) == count, f"{dataset}: wrong/duplicate sample count")
        require(cohort(rows) == cohort(prior), f"{dataset}: question/reference cohort mismatch")
        require(all(not r.get("error") and r.get("answer", "").strip() for r in rows), f"{dataset}: failed answers")
        manifest = read(RUN / f"full_{dataset}_sample_manifest.json")
        questions = {r.get("prompt", r.get("question")): r for r in manifest}
        for row in rows:
            d = row["bridge_diagnostics"]
            require(d["fingerprint_policy"] == "entity-local-window-v1", "Legacy fingerprint path used")
            for direction in ("up", "down"):
                require(0 <= d[f"actual_{direction}_depth"] <= d[f"{direction}_depth"] <= summary["metadata"]["depth_limit"], "Traversal exceeded budget")
            require(0 < d["candidate_chunk_count"] <= summary["metadata"]["candidate_chunk_budget"], "Invalid candidate pool")
            require(d["retrieved_chunk_count"] > 0 and d["retrieval_context_hash"], "Missing evidence/context hash")
            for source in d["retrieved_sources"]:
                require(source["chunk_id"] is not None and source["abstract_id"] is not None, "Missing chunk/abstract ID")
                require(source["source_id"].startswith("S") and source["source_file"] != "unspecified", "Missing source provenance")
                if dataset == "aalcr":
                    item = questions[row["question"]]
                    prefix = f"{item['document_category']}/{item['document_set_id']}/"
                    require(source["source_file"].startswith(prefix), "AA evidence escaped its document set")
        index_report = next(d for d in summary["metadata"]["datasets"] if d["dataset"] == dataset)
        context_path = ROOT / index_report["context_index"]
        vector_manifest = read(ROOT / "vec_db_cache" / (context_path.parent.name + ".db") / "semantic_manifest.json")
        require(vector_manifest["complete"] and vector_manifest["raw_chunks"] == raw_count, "Incomplete corpus index")
        groups = read(context_path.parent / "groups.json")
        require([i for group in groups for i in group] == list(range(raw_count)), "Incomplete/duplicate chunk coverage")
        require(vector_manifest["records"] == raw_count + len(groups), "Vector record count mismatch")
        cfg = summary["metadata"]["bridge_config"]
        with sqlite3.connect(f"file:{context_path}?mode=ro", uri=True) as db:
            require(db.execute("SELECT value FROM metadata WHERE key='complete'").fetchone()[0] == "true", "Incomplete context store")
            stored_config = json.loads(db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])
            require(stored_config["policy"] == "entity-local-window-v1" and stored_config["bits"] == cfg["semantic_signature_bits"] and stored_config["max_chars"] == cfg["context_max_chars"], "Context fingerprint policy/config mismatch")
            require(stored_config["encoder"] == vector_manifest["identity"]["encoder"], "Fingerprint/vector encoder mismatch")
            missing = db.execute("SELECT count(*) FROM pairs p LEFT JOIN contexts c ON c.hash=p.context_hash WHERE c.hash IS NULL").fetchone()[0]
            require(missing == 0, "Unpersisted entity/context association")
            require(db.execute("SELECT count(*) FROM pairs WHERE importance < ?", (cfg["entity_score_threshold"],)).fetchone()[0] == 0, "Below-threshold association survived")
            require(db.execute("SELECT count(*) FROM pairs WHERE start < 0 OR end <= start OR end-start > ?", (cfg["context_max_chars"],)).fetchone()[0] == 0, "Nonlocal/invalid context offsets")
            context_statistics = {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in ("pairs", "contexts", "node_vectors")}
        stats = index_report["context_index_report"]
        require(stats["mapped_entities"] == stats["native_cuckoo_entities"], "Native Cuckoo mapping incomplete")
        for key in ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore", "平均检索时间(秒)"):
            require(math.isfinite(metrics[key]), f"Missing/nonfinite metric: {key}")
        report["datasets"].append({"dataset": dataset, "successful_queries": count, "identical_prior_cohort": True,
            "raw_chunks_covered_exactly_once": raw_count, "leaf_abstracts": len(groups),
            "all_evidence_provenance_valid": True, "all_depths_within_budget": True,
            "all_context_links_persisted": True, "context_statistics": context_statistics})
    log = (RUN / "full_paced.log").read_text()
    report["summary_api_transient_retries"] = dict(Counter(re.findall(r"Summary API transient status=(\d+)", log)))
    report["passed"] = True
    (RUN / "final_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
