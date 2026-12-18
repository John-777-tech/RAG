"""Replay only v4 online retrieval; no rebuilding, answer generation or network.

Reuse the original AA100/MedQA1000 cohorts and finished indexes. Call the actual
production augment_prompt, including its original query encoder and prompt.
Keep every historical output immutable; save new timings in a separate folder.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
RUN = ROOT / "work/v4_full_retrieval"
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", EMBED_MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2")
os.environ.setdefault("MPLCONFIGDIR", str(RUN / "matplotlib"))


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "started_at": datetime.now(timezone.utc).isoformat(),
              "scope": "Query vector encoding + retrieval + completed production prompt assembly",
              "excludes": ["index/tree building", "model/index load and warmup", "answer generation"],
              "clock": "time.perf_counter", "query_workers": 1, "passes": 1,
              "warm_index": True, "api_calls": 0, "network_attempts": 0,
              "platform": platform.platform(), "datasets": []}
    previous = read(RUN / "report.json") if (RUN / "report.json").is_file() else None
    if previous:
        report["started_at"] = previous["started_at"]
        report["resumed_at"] = datetime.now(timezone.utc).isoformat()
        report["datasets"] = previous["datasets"]
    report["context_replay_note"] = (
        "The original native Cuckoo hash uses random_device and did not persist its seed. "
        "Reloading the same address map can change fingerprint-collision candidates. "
        "Context equality is audited and reported, not assumed. No retrieval algorithm or stored index is changed.")

    def deny_network(event, args):
        if event == "socket.connect":
            report["network_attempts"] += 1
            raise RuntimeError("Network is disabled for retrieval-only replay")

    sys.addaudithook(deny_network)
    # No experiment runner / SharedAPI is instantiated here.
    from benchmark.same_api_common import BridgeAdapter
    from rag_base import rag_complete as rag
    from rag_base import build_index
    from rag_base.bridge_enhancements import BridgeConfig
    from rag_base.bridge_retrieval import get_query_diagnostics
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    original = read(ROOT / "work/v4_run/full_report.json")
    mapping = {
        "chunks_per_abstract": "CHUNKS_PER_ABSTRACT", "adaptive_window": "ADAPTIVE_WINDOW",
        "min_window": "MIN_WINDOW", "max_window": "MAX_WINDOW",
        "window_similarity_threshold": "WINDOW_SIMILARITY_THRESHOLD",
        "hierarchy_branching_factor": "HIERARCHY_BRANCHING_FACTOR", "max_hierarchy_depth": "MAX_DEPTH",
        "adaptive_traversal": "ADAPTIVE_TRAVERSAL", "semantic_signature_bits": "SEMANTIC_SIGNATURE_BITS",
        "semantic_hamming_threshold": "SEMANTIC_HAMMING_THRESHOLD", "semantic_min_keep": "SEMANTIC_MIN_KEEP",
        "contextual_fingerprints": "CONTEXTUAL_FINGERPRINTS", "entity_priority_limit": "ENTITY_PRIORITY_LIMIT",
        "context_max_chars": "CONTEXT_MAX_CHARS", "initial_abstract_k": "INITIAL_ABSTRACT_K",
        "expansion_beam": "EXPANSION_BEAM", "max_candidate_chunks": "MAX_CANDIDATE_CHUNKS",
        "traversal_similarity_floor": "TRAVERSAL_SIMILARITY_FLOOR", "traversal_score_drop": "TRAVERSAL_SCORE_DROP",
        "entity_score_threshold": "ENTITY_SCORE_THRESHOLD", "fallback_abstract_k": "FALLBACK_ABSTRACT_K",
        "max_prompt_abstracts_per_layer": "MAX_PROMPT_ABSTRACTS_PER_LAYER"}
    for key, value in original["bridge_config"].items():
        os.environ["BRIDGE_" + mapping[key]] = str(int(value) if isinstance(value, bool) else value)
    os.environ.update(BRIDGE_FOREST_POLICY="weighted-context-v4", BRIDGE_STRICT_PROVENANCE="1",
                      BRIDGE_ANSWER_FORMAT=original["answer_format"])
    assert asdict(BridgeConfig.from_env()) == original["bridge_config"]
    report["bridge_config"] = asdict(BridgeConfig.from_env())
    report["source_sha256"] = {name: digest(ROOT / name) for name in
                               ["rag_base/rag_complete.py", "rag_base/bridge_retrieval.py",
                                "rag_base/bridge_enhancements.py", "benchmark/replay_bridge_full_timing.py"]}
    if previous:
        assert previous["bridge_config"] == report["bridge_config"]
        for key in ("rag_base/rag_complete.py", "rag_base/bridge_retrieval.py", "rag_base/bridge_enhancements.py"):
            assert previous["source_sha256"][key] == report["source_sha256"][key]
    protected = read(RUN / "protected_hashes.json")
    assert all(digest(p) == v for p, v in protected.items())
    for name, count in [("aalcr", 100), ("medqa", 1000)]:
        if any(x["dataset"] == name and x["samples"] == count for x in report["datasets"]):
            print(f"{name}: reusing {count} completed local timing records", flush=True)
            continue
        index_record = next(x for x in original["datasets"] if x["dataset"] == name)
        work = (ROOT / index_record["context_index"]).parent
        index_paths = [work / "entity_context.sqlite", ROOT / "abstract_forest_cache" /
                       f"abstract_forest_{work.name}_weighted-context-v4.pkl",
                       ROOT / "vec_db_cache" / (work.name + ".db") / "semantic_manifest.json"]
        index_hashes = {str(p): digest(p) for p in index_paths}
        assert all(p.is_file() for p in index_paths)
        adapter = BridgeAdapter(SimpleNamespace(name=name, v4_work=work))
        build_index.load_vec_db._db_table_map = {id(adapter.db): adapter.table}
        manifest = read(ROOT / f"work/v4_run/full_{name}_sample_manifest.json")
        predictions = read(PROJECT / f"outputs/bridge-rag-v4/{name}_predictions.json")
        prior = {x["question"]: x for x in predictions}
        assert len(manifest) == len(prior) == count
        stages = {}
        original_encode = adapter.model.encode
        original_retrieve = rag.retrieve_bridge_context
        original_prompt = rag.build_layered_bridge_prompt

        def encode(*args, **kwargs):
            start = time.perf_counter()
            value = original_encode(*args, **kwargs)
            elapsed = time.perf_counter() - start
            if "query_embedding_time" not in stages:
                stages["query_embedding_time"] = elapsed
            return value

        def retrieve(**kwargs):
            start = time.perf_counter()
            value = original_retrieve(**kwargs)
            stages["index_search_time"] = time.perf_counter() - start
            return value

        def prompt(*args, **kwargs):
            start = time.perf_counter()
            value = original_prompt(*args, **kwargs)
            stages["context_assembly_time"] = time.perf_counter() - start
            return value

        adapter.model.encode = encode
        rag.retrieve_bridge_context = retrieve
        rag.build_layered_bridge_prompt = prompt
        rows = read(RUN / f"{name}_timings.json") if (RUN / f"{name}_timings.json").is_file() else []
        print(f"{name}: loaded original index; replaying {count} local retrievals", flush=True)
        with open(os.devnull, "w") as quiet:
            for i, item in enumerate(manifest):
                query = item.get("prompt", item.get("question"))
                old = prior[query]
                if i < len(rows):
                    assert rows[i]["question_sha256"] == hashlib.sha256(query.encode()).hexdigest()
                    continue
                scope = f"{item['document_category']}/{item['document_set_id']}" if name == "aalcr" else None
                stages.clear()
                with contextlib.redirect_stdout(quiet):
                    built = rag.augment_prompt(query, adapter.db, forest=adapter.forest, nlp=adapter.nlp,
                                               search_method=7, k=3, model_name=original["model"], debug=False,
                                               max_hierarchy_depth=original["depth_limit"], chunks_per_node=5,
                                               subfolder_path=scope)
                full = rag.get_retrieval_time()
                diag = get_query_diagnostics()
                match = diag["retrieval_context_hash"] == old["bridge_diagnostics"]["retrieval_context_hash"]
                row = {"sample_index": item.get("sample_index", old.get("sample_index", i)),
                       "question_sha256": hashlib.sha256(query.encode()).hexdigest(),
                       "retrieval_time": full, **stages,
                       "other_online_overhead": full - sum(stages.values()),
                       "prompt_sha256": hashlib.sha256(built.encode()).hexdigest(),
                       "prior_context_matches": match, "retrieval_context_hash": diag["retrieval_context_hash"],
                       "factual_chunk_ids_match": [x["chunk_id"] for x in diag["retrieved_sources"]] ==
                                                   [x["chunk_id"] for x in old["bridge_diagnostics"]["retrieved_sources"]],
                       "candidate_chunk_count": diag["candidate_chunk_count"]}
                if not match:
                    row["context_differences"] = {key: {"old": old["bridge_diagnostics"][key], "new": diag[key]}
                                                  for key in old["bridge_diagnostics"] if old["bridge_diagnostics"][key] != diag[key]}
                rows.append(row)
                if not built or row["other_online_overhead"] < -0.0001:
                    write(RUN / f"{name}_timings.json", rows)
                    raise RuntimeError(f"{name} query {i}: replay context/timing mismatch")
                if (i + 1) % 50 == 0 or i + 1 == count:
                    write(RUN / f"{name}_timings.json", rows)
                    print(f"{name}: {i+1}/{count}, mean full retrieval {statistics.mean(r['retrieval_time'] for r in rows):.6f}s", flush=True)
        adapter.model.encode = original_encode
        rag.retrieve_bridge_context = original_retrieve
        rag.build_layered_bridge_prompt = original_prompt
        adapter.close()
        assert all(digest(p) == v for p, v in index_hashes.items())
        values = sorted(r["retrieval_time"] for r in rows)
        record = {"dataset": name, "samples": count, "context_matches": sum(r["prior_context_matches"] for r in rows),
                  "context_mismatch_indices": [i for i,r in enumerate(rows) if not r["prior_context_matches"]],
                  "mean": statistics.mean(values), "median": statistics.median(values),
                  "p95": values[int(0.95*(count-1))], "max": max(values),
                  "stage_means": {key: statistics.mean(r[key] for r in rows) for key in
                                  ["query_embedding_time", "index_search_time", "context_assembly_time", "other_online_overhead"]},
                  "original_core_retrieval_mean": statistics.mean(r["retrieval_time"] for r in predictions),
                  "index_hashes_unchanged": index_hashes}
        report["datasets"].append(record)
        write(RUN / "report.json", report)
        del adapter
    assert all(digest(p) == v for p, v in protected.items())
    assert report["network_attempts"] == 0
    report.update(passed=True, completed_at=datetime.now(timezone.utc).isoformat(),
                  protected_historical_files_unchanged=len(protected))
    write(RUN / "report.json", report)
    print(json.dumps({"passed": True, "api_calls": 0, "means": {r["dataset"]: r["mean"] for r in report["datasets"]}}), flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
