"""Read-only timing/consistency probes; variants are not production changes."""
import inspect
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import hashlib

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work/same_api_100/deps"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    network = [0]
    def deny(event, args):
        if event == "socket.connect":
            network[0] += 1
            raise RuntimeError("No network in speed probes")
    sys.addaudithook(deny)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.same_api_common import BridgeAdapter, PromptBuilder
    from rag_base import bridge_query_fast as fast
    from rag_base import bridge_retrieval as br
    from rag_base.bridge_enhancements import BridgeConfig
    from rag_base.context_encoder import ContextEncoder
    torch.set_num_threads(1)
    cfg = read(ROOT / "work/v4_run/full_report.json")
    for key, value in cfg["bridge_config"].items():
        name = "BRIDGE_MAX_DEPTH" if key == "max_hierarchy_depth" else "BRIDGE_" + key.upper()
        os.environ[name] = str(int(value)) if isinstance(value, bool) else str(value)
    os.environ["BRIDGE_STRICT_PROVENANCE"] = "1"
    assert asdict(BridgeConfig.from_env()) == cfg["bridge_config"]
    out = PROJECT / "outputs/bridge-speed-options"
    protected = read(PROJECT / "outputs/bridge-fast-query/verification.json")["protected_sha256"]
    for folder in ["bridge-fast-query", "same-api-100", "bridge-cache-fix", "bridge-rag-updated-comparison"]:
        protected.update({str(p): sha(p) for p in (PROJECT / "outputs" / folder).rglob("*") if p.is_file()})
    assert all(sha(Path(path)) == value for path, value in protected.items())
    report = {"passed": False, "api_calls": 0, "network_attempts": 0, "production_unchanged": False,
              "protocol": "20 context-count-stratified questions per dataset; local warm serial complete retrieval, CPU/BLAS 1; no generation or answer quality evaluation",
              "datasets": []}
    builder = PromptBuilder()
    for name in ("aalcr", "medqa"):
        record = next(x for x in cfg["datasets"] if x["dataset"] == name)
        adapter = BridgeAdapter(SimpleNamespace(name=name, v4_work=(ROOT / record["context_index"]).parent))
        examples = read(ROOT / f"work/same_api_100/full_{name}_100_manifest.json")
        previous = read(PROJECT / f"outputs/bridge-fast-query/{name}_rows.json")
        ordered = sorted(range(100), key=lambda i: previous[i]["after"]["diagnostics"]["query_performance"].get("available_context_texts", 0))
        indices = [ordered[round(i * 99 / 19)] for i in range(20)]
        state = SimpleNamespace(row=None)
        original_select = fast.select_exact_seeds
        original_rank = fast._rank_candidates
        original_encode = ContextEncoder.encode

        def rank(*args, **kwargs):
            start = time.perf_counter()
            result = original_rank(*args, **kwargs)
            state.row["rank_time"] += time.perf_counter() - start
            return result

        def encode(self, texts):
            start = time.perf_counter()
            result = original_encode(self, texts)
            state.row["context_encode_time"] += time.perf_counter() - start
            return result

        def make_variant(mode):
            source = inspect.getsource(original_select)
            if mode == "global_gate":
                old = '            vector = packed.context_encoder.encode([text])[0]\n            stats["encoded_context_texts"] += 1'
                assert source.count(old) == 1
                source = source.replace(old, "            vector = query_embedding")
            elif mode == "no_local_gate":
                needle = '    candidate_ids = np.asarray(ids, dtype=np.int64)'
                source = source.replace(needle, needle + '\n    return [packed.nodes[positions[i]] for i in order[:config.initial_abstract_k]], stats')
            elif mode == "shortlist128":
                needle = '    candidate_ids = np.asarray(ids, dtype=np.int64)'
                source = source.replace(needle, needle + '\n    allowed = {ids[i] for i in order[:128]}\n    entity_pairs = [(entity, [pair for pair in pairs if pair in allowed]) for entity, pairs in entity_pairs]')
            namespace = dict(original_select.__globals__)
            exec(compile(source, "<diagnostic-only-variant>", "exec"), namespace)
            return namespace[original_select.__name__]

        modes = {"current": original_select}
        rows = []
        try:
            fast._rank_candidates = rank
            ContextEncoder.encode = encode
            modes.update({mode: make_variant(mode) for mode in ["global_gate", "no_local_gate", "shortlist128"]})
            def run(item, mode):
                fast.select_exact_seeds = modes[mode]
                state.row = {"rank_time": 0., "context_encode_time": 0.}
                question = item.get("prompt", item.get("question"))
                scope = f"{item['document_category']}/{item['document_set_id']}" if name == "aalcr" else ""
                start = time.perf_counter()
                vector = adapter.model.encode([question], normalize_embeddings=True)[0]
                encoded = time.perf_counter()
                evidence = adapter.retrieve(question, vector, scope)
                searched = time.perf_counter()
                prompt, _ = builder.build(question, evidence)
                ended = time.perf_counter()
                state.row.update(total=ended - start, query_encoding=encoded - start, retrieval=searched - encoded,
                    prompt_assembly=ended - searched, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    diagnostics=evidence.diagnostics)
                return state.row
            with threadpool_limits(limits=1):
                for mode in modes:
                    run(examples[indices[0]], mode)
                for j, i in enumerate(indices):
                    names = list(modes)
                    names = names[j % 4:] + names[:j % 4]
                    pair = {mode: run(examples[i], mode) for mode in names}
                    for mode in modes:
                        current, variant = pair["current"]["diagnostics"], pair[mode]["diagnostics"]
                        current_chunks = {x["chunk_id"] for x in current["retrieved_sources"]}
                        variant_chunks = {x["chunk_id"] for x in variant["retrieved_sources"]}
                        current_seeds, variant_seeds = set(current["initial_abstract_ids"]), set(variant["initial_abstract_ids"])
                        pair[mode]["same_prompt"] = pair[mode]["prompt_sha256"] == pair["current"]["prompt_sha256"]
                        pair[mode]["chunk_overlap"] = len(current_chunks & variant_chunks) / max(1, len(current_chunks))
                        pair[mode]["seed_overlap"] = len(current_seeds & variant_seeds) / max(1, len(current_seeds))
                    pair["original_cohort_index"] = i
                    rows.append(pair)
                summary = {"dataset": name, "samples": 20, "modes": {}}
                for mode in modes:
                    summary["modes"][mode] = {key: statistics.mean(row[mode][key] for row in rows)
                        for key in ("total", "query_encoding", "retrieval", "prompt_assembly", "rank_time", "context_encode_time", "same_prompt", "chunk_overlap", "seed_overlap")}
                report["datasets"].append(summary)
                write(out / f"{name}_rows.json", rows)
                write(out / "report.json", report)
                print(json.dumps(summary), flush=True)
        finally:
            fast.select_exact_seeds = original_select
            fast._rank_candidates = original_rank
            ContextEncoder.encode = original_encode
            adapter.close()
    assert network[0] == 0
    assert all(sha(Path(path)) == value for path, value in protected.items())
    report.update(passed=True, production_unchanged=True, network_attempts=network[0])
    write(out / "report.json", report)
    print("SPEED_OPTIONS_COMPLETE api_calls=0", flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
