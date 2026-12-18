"""Read-only profile of the production cache fix, with a local dense control.

No API calls, index construction, production changes, or table updates. The
query-vector reuse mode is an in-memory diagnostic only, for normalized inputs.
"""
from __future__ import annotations

import hashlib
import inspect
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
OUT = PROJECT / "outputs/bridge-post-cache-diagnosis"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work/same_api_100/deps"))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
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


def instrument(original, mark):
    before = {
        "    config = config or BridgeConfig.from_env()": None,
        "    record_cache = get_bridge_record_cache(db, table_name)": "config_plan",
        "    pair_to_node, all_nodes = _forest_node_maps(forest, subfolder_path)": "record_cache",
        "    entities = _recognize_entities(query, nlp)": "cached_maps",
        "    if lookup_pair_ids is None:": "entity_recognition",
        "    initial_nodes: list[object] = []": "lookup_setup",
        "    query_signatures = (_query_context_signatures(query, [entity for entity, pairs in entity_pairs if pairs], embed_model, config)": "cuckoo_lookup_and_scope",
        "    for entity, raw_pair_ids in entity_pairs:": "context_signatures",
        "    used_fallback = not initial_nodes": "entity_context_filter",
        "    skipped_for_budget = 0": "semantic_fallback",
        "    candidate_records = []": "empty_candidate_fallback",
        "    similarities = cosine_similarity_batch(": "chunk_vector_gather",
        "    ranked_chunks = list(zip(similarities, candidate_records))": "chunk_similarity",
        "    global_abstracts, relational_abstracts = _rank_abstracts_for_prompt(": "chunk_topk",
        "    import hashlib": "summary_rank_and_format",
        "    if debug:": "diagnostics_and_hash",
        "    return BridgeRetrievalResult(": "finalize",
    }
    after = {"        seed_similarities = ": "seed_similarity",
             "        ranked = sorted(zip(seed_similarities, initial_nodes)": "seed_weighted_sort",
             "        initial_nodes = [node for _, node in ranked[:config.initial_abstract_k]]": "seed_topk",
             "        expanded_nodes, factual_nodes, actual_depth = _guided_expansion(": "tree_traversal",
             "        candidate_chunk_ids, skipped_for_budget = _bounded_fact_ids(": "candidate_budget"}
    lines, found = [], set()
    for line in inspect.getsource(original).splitlines():
        if line in before:
            lines.append("    _stage_mark(" + repr(before[line]) + ")")
            found.add(line)
        lines.append(line)
        for prefix, stage in after.items():
            if line.startswith(prefix):
                lines.append("        _stage_mark(" + repr(stage) + ")")
    assert found == set(before), set(before) - found
    context = dict(original.__globals__, _stage_mark=mark)
    exec(compile("\n".join(lines) + "\n", "<read-only-post-cache-profile>", "exec"), context)
    return context[original.__name__]


def main():
    network = [0]
    def deny(event, args):
        if event == "socket.connect":
            network[0] += 1
            raise RuntimeError("Network disabled for local timing diagnosis")
    sys.addaudithook(deny)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.same_api_common import Corpus, DenseRetriever, BridgeAdapter, PromptBuilder
    from rag_base import bridge_retrieval as br
    from rag_base.bridge_enhancements import BridgeConfig
    torch.set_num_threads(1)
    config = read(ROOT / "work/v4_run/full_report.json")
    for key, value in config["bridge_config"].items():
        name = "BRIDGE_MAX_DEPTH" if key == "max_hierarchy_depth" else "BRIDGE_" + key.upper()
        os.environ[name] = str(int(value)) if isinstance(value, bool) else str(value)
    os.environ["BRIDGE_STRICT_PROVENANCE"] = "1"
    assert asdict(BridgeConfig.from_env()) == config["bridge_config"]
    protected = read(ROOT / "work/same_api_100/protected_previous_hashes.json")
    for dataset in read(ROOT / "work/v4_full_retrieval/report.json")["datasets"]:
        protected.update(dataset["index_hashes_unchanged"])
    extra = [ROOT / "rag_base/bridge_retrieval.py", ROOT / "rag_base/bridge_enhancements.py"]
    for directory in ("same-api-100", "bridge-cache-fix"):
        extra += [path for path in (PROJECT / "outputs" / directory).iterdir() if path.is_file()]
    extra += [ROOT / path for path in read(ROOT / "work/same_api_100/study_source_hashes.json")]
    protected.update({str(path): sha(path) for path in extra})
    assert all(sha(path) == value for path, value in protected.items())
    report = {"passed": False, "api_calls": 0, "network_attempts": 0,
              "protocol": "Same AA100/Med100; current production code; warm serial queries; CPU/BLAS 1; interleaved Naive, Ours and instrumented Ours; complete encoding/retrieval/prompt timing; no answer generation",
              "production_source_sha256": sha(ROOT / "rag_base/bridge_retrieval.py"),
              "datasets": [], "protected_sha256": protected}
    builder = PromptBuilder()
    for name in ("aalcr", "medqa"):
        corpus = Corpus(name)
        corpus.warm_dense()
        dense = DenseRetriever(corpus)
        adapter = BridgeAdapter(corpus)
        examples = read(ROOT / f"work/same_api_100/full_{name}_100_manifest.json")
        state = SimpleNamespace(row=None, mode="normal", in_context=False, stage_start=0., query="", vector=None, pairs=[])
        original_retrieve = br.retrieve_bridge_context
        original_context = br._query_context_signatures
        original_filter = br._semantic_filter_pair_ids
        original_encode = adapter.model.encode

        def mark(stage):
            now = time.perf_counter()
            if stage is not None:
                state.row["stages"][stage] = state.row["stages"].get(stage, 0.) + now - state.stage_start
            state.stage_start = now

        def encode(texts, *args, **kwargs):
            if not state.in_context:
                return original_encode(texts, *args, **kwargs)
            start = time.perf_counter()
            row = state.row
            row["context_texts"].extend(texts)
            row["context_encode_requests"] += 1
            if state.mode == "reuse" and state.query in texts:
                missing = [text for text in texts if text != state.query]
                values = original_encode(missing, *args, **kwargs) if missing else []
                mapping = dict(zip(missing, values))
                mapping[state.query] = state.vector
                row["actual_context_encoder_calls"] += int(bool(missing))
                value = np.stack([mapping[text] for text in texts])
            else:
                value = original_encode(texts, *args, **kwargs)
                row["actual_context_encoder_calls"] += 1
            row["context_encode_time"] += time.perf_counter() - start
            return value

        def contexts(*args, **kwargs):
            state.in_context = True
            try:
                return original_context(*args, **kwargs)
            finally:
                state.in_context = False

        def semantic(*args, **kwargs):
            # Keep references only; count pair types after the timed query.
            state.pairs.append((args[1], args[2], args[3]))
            return original_filter(*args, **kwargs)

        def run(item, mode):
            question = item.get("prompt", item.get("question", ""))
            scope = f"{item['document_category']}/{item['document_set_id']}" if name == "aalcr" else ""
            state.mode = mode
            state.query = question
            state.pairs = []
            state.row = {"stages": {}, "context_encode_time": 0., "context_texts": [], "context_encode_requests": 0, "actual_context_encoder_calls": 0}
            br.retrieve_bridge_context = profiled if mode == "profiled" else original_retrieve
            start = time.perf_counter()
            state.vector = adapter.model.encode([question], normalize_embeddings=True)[0]
            encoded = time.perf_counter()
            retriever = dense if mode == "naive" else adapter
            evidence = retriever.retrieve(question, state.vector, scope)
            searched = time.perf_counter()
            prompt, _ = builder.build(question, evidence)
            done = time.perf_counter()
            row = state.row
            row.update(total=done - start, query_encoding=encoded - start, retrieval=searched - encoded,
                       prompt_assembly=done - searched, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                       diagnostics=evidence.diagnostics)
            texts = row.pop("context_texts")
            row["unique_context_texts"] = len(set(texts))
            row["full_query_reencoded_as_context"] = int(question in texts)
            row["raw_pairs_missing_entity_context"] = sum(not getattr(nodes[pair_id], "entity_context_signatures", {}).get(entity)
                for entity, pairs, nodes in state.pairs for pair_id in pairs)
            return row

        rows = []
        try:
            adapter.model.encode = encode
            br._query_context_signatures = contexts
            br._semantic_filter_pair_ids = semantic
            profiled = instrument(original_retrieve, mark)
            with threadpool_limits(limits=1):
                for mode in ("naive", "normal", "profiled"):
                    run(examples[0], mode)
                for i, item in enumerate(examples):
                    modes = ["naive", "normal", "profiled"]
                    modes = modes[i % 3:] + modes[:i % 3]
                    row = {mode: run(item, mode) for mode in modes}
                    row["same_prompt"] = row["normal"]["prompt_sha256"] == row["profiled"]["prompt_sha256"]
                    row["same_diagnostics"] = row["normal"]["diagnostics"] == row["profiled"]["diagnostics"]
                    rows.append(row)
                    if (i + 1) % 25 == 0:
                        print(f"{name}: local control/profile {i + 1}/100", flush=True)
                assert all(row["same_prompt"] and row["same_diagnostics"] for row in rows)
                # Same full cohorts for the diagnostic reuse experiment.
                for item, row in zip(examples, rows):
                    row["reuse"] = run(item, "reuse")
                    row["reuse_same_prompt"] = row["reuse"]["prompt_sha256"] == row["normal"]["prompt_sha256"]
                    row["reuse_same_diagnostics"] = row["reuse"]["diagnostics"] == row["normal"]["diagnostics"]
            assert all(row["reuse_same_prompt"] and row["reuse_same_diagnostics"] for row in rows)
            write(OUT / f"{name}_rows.json", rows)
            summary = {"dataset": name, "questions": len(rows), "profile_identical_prompts": 100,
                       "profile_identical_diagnostics": 100, "reuse_identical_prompts": 100, "reuse_identical_diagnostics": 100}
            for mode in ("naive", "normal", "profiled", "reuse"):
                summary[mode] = {key: statistics.mean(row[mode][key] for row in rows)
                                 for key in ("total", "query_encoding", "retrieval", "prompt_assembly", "context_encode_time", "context_encode_requests", "actual_context_encoder_calls", "unique_context_texts", "full_query_reencoded_as_context", "raw_pairs_missing_entity_context")}
            stages = {stage for row in rows for stage in row["profiled"]["stages"]}
            summary["stages"] = {stage: statistics.mean(row["profiled"]["stages"].get(stage, 0.) for row in rows) for stage in sorted(stages)}
            for key in ("raw_entity_abstract_pairs", "retained_entity_abstract_pairs", "candidate_chunk_count"):
                summary[key] = statistics.mean(row["normal"]["diagnostics"][key] for row in rows)
            summary["entities"] = statistics.mean(len(row["normal"]["diagnostics"]["entities"]) for row in rows)
            report["datasets"].append(summary)
            write(OUT / "report.json", report)
            print(json.dumps(summary), flush=True)
        finally:
            br.retrieve_bridge_context = original_retrieve
            br._query_context_signatures = original_context
            br._semantic_filter_pair_ids = original_filter
            adapter.model.encode = original_encode
            adapter.close()
        del corpus, dense, adapter
    assert network[0] == 0
    assert all(sha(path) == value for path, value in protected.items())
    report.update(passed=True, network_attempts=network[0], production_indexes_results_unchanged=True)
    write(OUT / "report.json", report)
    print("POST_CACHE_DIAGNOSIS_COMPLETE api_calls=0", flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
