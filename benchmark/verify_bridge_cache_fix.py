"""Compare the saved pre-fix retriever with production using one loaded index.

Local retrieval only. An audit hook forbids network connections. Historical
results, tables, index files and the common baseline pipeline are read-only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
OUT = ROOT / "work/bridge_cache_fix"
PUBLISHED = PROJECT / "outputs/bridge-cache-fix"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work/same_api_100/deps"))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    network = [0]
    def deny(event, args):
        if event == "socket.connect":
            network[0] += 1
            raise RuntimeError("Network disabled: cache equivalence verification")
    sys.addaudithook(deny)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.same_api_common import BridgeAdapter, PromptBuilder
    from rag_base import bridge_retrieval as br
    from rag_base.bridge_enhancements import BridgeConfig
    torch.set_num_threads(1)
    config = read(ROOT / "work/v4_run/full_report.json")
    for key, value in config["bridge_config"].items():
        name = "BRIDGE_MAX_DEPTH" if key == "max_hierarchy_depth" else "BRIDGE_" + key.upper()
        os.environ[name] = str(int(value)) if isinstance(value, bool) else str(value)
    os.environ["BRIDGE_STRICT_PROVENANCE"] = "1"
    assert asdict(BridgeConfig.from_env()) == config["bridge_config"]
    before_path = OUT / "bridge_retrieval_before.py"
    spec = importlib.util.spec_from_file_location("bridge_retrieval_before_cache_fix", before_path)
    before = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = before
    spec.loader.exec_module(before)
    assert "_query_context_signatures" not in before.__dict__, "Expected the saved pre-fix source"

    protected = read(ROOT / "work/same_api_100/protected_previous_hashes.json")
    for dataset in read(ROOT / "work/v4_full_retrieval/report.json")["datasets"]:
        protected.update(dataset["index_hashes_unchanged"])
    extra = list((PROJECT / "outputs/same-api-100").glob("*"))
    extra += list((ROOT / "benchmark/results/same_api_100").glob("*"))
    extra += [ROOT / path for path in read(ROOT / "work/same_api_100/study_source_hashes.json")]
    protected.update({str(path): sha(path) for path in extra if path.is_file()})
    assert all(sha(path) == value for path, value in protected.items())
    report = {"passed": False, "api_calls": 0, "network_attempts": 0,
              "protocol": "Original AA100 and Med100; one loaded native filter per dataset; alternating before/after serial replay; warm indexes; CPU/BLAS one thread; query encoding + retrieval + full common prompt assembly",
              "query_vector_reuse": False,
              "before_source_sha256": sha(before_path),
              "after_source_sha256": sha(ROOT / "rag_base/bridge_retrieval.py"),
              "datasets": [], "protected_sha256": protected}
    builder = PromptBuilder()
    for name in ("aalcr", "medqa"):
        record = next(x for x in config["datasets"] if x["dataset"] == name)
        adapter = BridgeAdapter(SimpleNamespace(name=name, v4_work=(ROOT / record["context_index"]).parent))
        # The old and new implementations share the exact same vectors/filter
        # in memory, avoiding native Cuckoo seed changes between index loads.
        for key in ("_DB_CACHE", "_FOREST_EMBEDDINGS", "_FOREST_SIGNATURES", "_QUERY_DIAGNOSTICS"):
            setattr(before, key, getattr(br, key))
        examples = read(ROOT / f"work/same_api_100/full_{name}_100_manifest.json")
        old_retrieve = br.retrieve_bridge_context
        original_encode = adapter.model.encode
        original_build_maps = br._build_forest_node_maps
        state = SimpleNamespace(counts=None, map_builds=0)

        def encode(texts, *args, **kwargs):
            if state.counts is not None:
                state.counts["encoder_calls"] += 1
                state.counts["encoded_texts"].extend(texts)
            return original_encode(texts, *args, **kwargs)

        def maps(*args, **kwargs):
            state.map_builds += 1
            return original_build_maps(*args, **kwargs)

        def run(item, mode):
            question = item.get("prompt", item.get("question", ""))
            scope = f"{item['document_category']}/{item['document_set_id']}" if name == "aalcr" else ""
            br.retrieve_bridge_context = before.retrieve_bridge_context if mode == "before" else old_retrieve
            state.counts = {"encoder_calls": 0, "encoded_texts": []}
            start = time.perf_counter()
            vector = adapter.model.encode([question], normalize_embeddings=True)[0]
            embedded = time.perf_counter()
            # Counts below concern context encoding, excluding the initial query.
            state.counts = {"encoder_calls": 0, "encoded_texts": []}
            evidence = adapter.retrieve(question, vector, scope)
            searched = time.perf_counter()
            prompt, _ = builder.build(question, evidence)
            finished = time.perf_counter()
            result = {"query_sha256": hashlib.sha256(question.encode()).hexdigest(),
                      "full_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                      "retrieval_context_sha256": evidence.diagnostics["retrieval_context_hash"],
                      "total": finished - start, "query_encoding": embedded - start,
                      "retrieval": searched - embedded, "prompt_assembly": finished - searched,
                      "context_encoder_calls": state.counts["encoder_calls"],
                      "encoded_context_texts": len(state.counts["encoded_texts"]),
                      "unique_context_texts": len(set(state.counts["encoded_texts"])),
                      "diagnostics": evidence.diagnostics}
            state.counts = None
            return result

        rows = []
        try:
            adapter.model.encode = encode
            br._build_forest_node_maps = maps
            with threadpool_limits(limits=1):
                for mode in ("before", "after"):
                    run(examples[0], mode)
                for i, item in enumerate(examples):
                    pair = {mode: run(item, mode) for mode in (("before", "after") if i % 2 == 0 else ("after", "before"))}
                    pair["same_prompt"] = pair["before"]["full_prompt_sha256"] == pair["after"]["full_prompt_sha256"]
                    pair["same_diagnostics"] = pair["before"]["diagnostics"] == pair["after"]["diagnostics"]
                    rows.append(pair)
                    if (i + 1) % 25 == 0:
                        print(f"{name}: compared {i + 1}/100 questions", flush=True)
            write(OUT / f"{name}_rows.json", rows)
            assert all(row["same_prompt"] and row["same_diagnostics"] for row in rows), f"{name}: retrieval changed"
            assert state.map_builds == 0, "Unexpected index map rebuild during warm retrieval"
            assert all(row["after"]["context_encoder_calls"] <= 1 for row in rows)
            summary = {"dataset": name, "questions": len(rows), "identical_prompts": sum(row["same_prompt"] for row in rows),
                       "identical_diagnostics": sum(row["same_diagnostics"] for row in rows),
                       "warm_query_forest_map_rebuilds": state.map_builds}
            for mode in ("before", "after"):
                summary[mode] = {key: statistics.mean(row[mode][key] for row in rows)
                                 for key in ("total", "query_encoding", "retrieval", "prompt_assembly", "context_encoder_calls", "encoded_context_texts", "unique_context_texts")}
                summary[mode]["p95"] = float(np.percentile([row[mode]["total"] for row in rows], 95))
            summary["speedup"] = summary["before"]["total"] / summary["after"]["total"]
            report["datasets"].append(summary)
            write(OUT / "report.json", report)
            print(json.dumps(summary), flush=True)
        finally:
            br.retrieve_bridge_context = old_retrieve
            br._build_forest_node_maps = original_build_maps
            adapter.model.encode = original_encode
            adapter.close()
    assert network[0] == 0
    assert all(sha(path) == value for path, value in protected.items())
    report.update(passed=True, protected_files_unchanged=True, network_attempts=network[0])
    write(OUT / "report.json", report)
    write(PUBLISHED / "verification.json", report)
    for name in ("aalcr", "medqa"):
        write(PUBLISHED / f"{name}_rows.json", read(OUT / f"{name}_rows.json"))
    print("CACHE_FIX_VERIFIED api_calls=0", flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
