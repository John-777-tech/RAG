"""Read-only local latency diagnosis. Never build an index or call an answer API.

The production retriever is copied in memory with lightweight stage markers.
Transient cache/batch probes are diagnostic experiments, not deployed changes.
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
OUT = ROOT / "work/bridge_latency_diagnosis"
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def instrument(original, globals_dict, mark):
    source = inspect.getsource(original)
    before = {
        '    config = config or BridgeConfig.from_env()': None,
        '    record_cache = get_bridge_record_cache(db, table_name)': "config_plan",
        '    pair_to_node, all_nodes = _forest_node_maps(forest)': "record_cache",
        '    if subfolder_path:': "forest_maps",
        '    entities = _recognize_entities(query, nlp)': "scope_filter",
        '    if lookup_pair_ids is None:': "entity_recognition",
        '    initial_nodes: list[object] = []': "lookup_setup",
        '    used_fallback = not initial_nodes': "entity_lookup_and_context_filter",
        '    skipped_for_budget = 0': "first_fallback",
        '    candidate_records = []': "empty_candidate_fallback",
        '    similarities = cosine_similarity_batch(': "gather_chunk_vectors",
        '    ranked_chunks = list(zip(similarities, candidate_records))': "chunk_similarity",
        '    global_abstracts, relational_abstracts = _rank_abstracts_for_prompt(': "chunk_sort_topk",
        '    import hashlib': "abstract_ranking_format",
        '    if debug:': "diagnostics_hash",
        '    return BridgeRetrievalResult(': "debug_finalize",
    }
    after = {
        '        seed_similarities = ': "seed_similarity",
        '        ranked = sorted(zip(seed_similarities, initial_nodes)': "seed_ranking",
        '        initial_nodes = [node for _, node in ranked[:config.initial_abstract_k]]': "seed_topk",
        '        expanded_nodes, factual_nodes, actual_depth = _guided_expansion(': "tree_traversal",
        '        candidate_chunk_ids, skipped_for_budget = _bounded_fact_ids(': "candidate_selection",
    }
    lines, seen = [], set()
    for line in source.splitlines():
        if line in before:
            lines.append("    _probe_mark(" + repr(before[line]) + ")")
            seen.add(line)
        lines.append(line)
        for prefix, label in after.items():
            if line.startswith(prefix):
                lines.append("        _probe_mark(" + repr(label) + ")")
    assert seen == set(before), set(before) - seen
    context = dict(globals_dict, _probe_mark=mark)
    exec(compile("\n".join(lines)+"\n", str(OUT / "in_memory_instrumented_retriever.py"), "exec"), context)
    return context[original.__name__]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    network = [0]
    def deny(event, args):
        if event == "socket.connect":
            network[0] += 1
            raise RuntimeError("Network disabled for local diagnosis")
    sys.addaudithook(deny)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.same_api_common import BridgeAdapter, PromptBuilder
    from rag_base import bridge_retrieval as br
    from rag_base.bridge_enhancements import BridgeConfig
    from trag_tree import hash as native
    torch.set_num_threads(1)
    config = read(ROOT / "work/v4_run/full_report.json")
    for key, value in config["bridge_config"].items():
        name = "BRIDGE_MAX_DEPTH" if key == "max_hierarchy_depth" else "BRIDGE_" + key.upper()
        os.environ[name] = str(int(value)) if isinstance(value, bool) else str(value)
    os.environ["BRIDGE_STRICT_PROVENANCE"] = "1"
    assert asdict(BridgeConfig.from_env()) == config["bridge_config"]
    protected_paths = list((PROJECT / "outputs/same-api-100").glob("*"))
    protected_paths += [ROOT / p for p in read(ROOT / "work/same_api_100/study_source_hashes.json")]
    protected_paths += [ROOT / p for p in ["rag_base/bridge_retrieval.py", "rag_base/bridge_enhancements.py", "entity/ruler.py"]]
    protected = {str(p): sha(p) for p in protected_paths if p.is_file()}
    report = {"api_calls": 0, "network_attempts": 0, "passed": False,
              "protocol": "Same original AA100/Med100, warmed indexes, CPU one thread, local retrieval only; cache/batch probes are not production changes",
              "datasets": [], "source_sha256": protected}
    builder = PromptBuilder()
    for name in ("aalcr", "medqa"):
        record = next(x for x in config["datasets"] if x["dataset"] == name)
        work = (ROOT / record["context_index"]).parent
        adapter = BridgeAdapter(SimpleNamespace(name=name, v4_work=work))
        examples = read(ROOT / f"work/same_api_100/full_{name}_100_manifest.json")
        state = SimpleNamespace(row=None, mode="normal", semantic=False, cache={}, entities=[], scope="", start=0.0)
        original_retrieve = br.retrieve_bridge_context
        original_encode = adapter.model.encode
        originals = {key:getattr(br,key) for key in ["_semantic_filter_pair_ids", "local_contexts", "embedding_to_lsh_signature", "_recognize_entities", "_forest_node_maps"]}
        original_lookup = native.cuckoo_lookup_pair_ids
        full_map, full_nodes = originals["_forest_node_maps"](adapter.forest)
        scoped_maps = {"": (full_map,full_nodes)}
        if name == "aalcr":
            for scope in {f"{x['document_category']}/{x['document_set_id']}" for x in examples}:
                nodes = [n for n in full_nodes if br._path_matches(n.meta.get("subfolder_path", ""),scope)]
                scoped_maps[scope] = ({n.get_pair_id():n for n in nodes},nodes)

        def mark(label):
            now = time.perf_counter()
            if label is not None:
                state.row["phases"][label] = state.row["phases"].get(label,0.0) + now - state.start
            state.start = now

        def local(*args, **kwargs):
            start=time.perf_counter();value=originals["local_contexts"](*args,**kwargs)
            state.row["context_window_time"] += time.perf_counter()-start
            return value

        def signature(*args, **kwargs):
            start=time.perf_counter();value=originals["embedding_to_lsh_signature"](*args,**kwargs)
            state.row["signature_time"] += time.perf_counter()-start
            return value

        def recognize(*args, **kwargs):
            value=originals["_recognize_entities"](*args,**kwargs);state.entities=value
            return value

        def semantic(*args, **kwargs):
            old=state.semantic;state.semantic=True
            try:return originals["_semantic_filter_pair_ids"](*args,**kwargs)
            finally:state.semantic=old

        def lookup(*args, **kwargs):
            start=time.perf_counter();value=original_lookup(*args,**kwargs)
            state.row["cuckoo_lookup_time"] += time.perf_counter()-start
            state.row["cuckoo_calls"] += 1
            return value

        def encode(texts, *args, **kwargs):
            if not state.semantic:
                return original_encode(texts,*args,**kwargs)
            row=state.row;row["context_encode_requests"]+=1;row["context_texts"].extend(texts)
            start=time.perf_counter()
            if state.mode == "batched_maps" and not row["batch_prepared"]:
                preparation=time.perf_counter()
                all_texts=[]
                for entity in state.entities:
                    all_texts.extend(w["text"] for w in originals["local_contexts"](row["query"],entity,max_chars=BridgeConfig.from_env().context_max_chars))
                missing=list(dict.fromkeys(t for t in all_texts if t not in state.cache))
                row["batch_preparation_time"] += time.perf_counter()-preparation
                if missing:
                    values=original_encode(missing,normalize_embeddings=True,batch_size=64)
                    state.cache.update(zip(missing,values));row["actual_context_encode_calls"]+=1;row["actual_context_encoded_texts"]+=len(missing)
                row["batch_prepared"]=True
            if state.mode in ("memo", "memo_maps", "batched_maps"):
                missing=list(dict.fromkeys(t for t in texts if t not in state.cache))
                if missing:
                    values=original_encode(missing,*args,**kwargs);state.cache.update(zip(missing,values))
                    row["actual_context_encode_calls"]+=1;row["actual_context_encoded_texts"]+=len(missing)
                value=np.stack([state.cache[t] for t in texts])
            else:
                value=original_encode(texts,*args,**kwargs);row["actual_context_encode_calls"]+=1;row["actual_context_encoded_texts"]+=len(texts)
            row["context_encode_time"]+=time.perf_counter()-start
            return value

        def maps(forest):
            if state.mode in ("memo_maps", "batched_maps"):
                return scoped_maps[state.scope]
            return originals["_forest_node_maps"](forest)

        def run(item, mode):
            query=item.get("prompt",item.get("question"))
            state.mode=mode;state.semantic=False;state.cache={};state.entities=[]
            state.scope=f"{item['document_category']}/{item['document_set_id']}" if name=="aalcr" else ""
            row={"query":query,"phases":{},"context_window_time":0.,"signature_time":0.,"context_encode_time":0.,
                 "batch_preparation_time":0.,"context_encode_requests":0,"actual_context_encode_calls":0,
                 "actual_context_encoded_texts":0,"context_texts":[],"batch_prepared":False,"cuckoo_lookup_time":0.,"cuckoo_calls":0}
            state.row=row
            start=time.perf_counter();vector=adapter.model.encode([query],normalize_embeddings=True)[0];embedded=time.perf_counter()
            if mode in ("memo", "memo_maps", "batched_maps"):state.cache[query]=vector
            evidence=adapter.retrieve(query,vector,state.scope);searched=time.perf_counter()
            prompt,_=builder.build(query,evidence);finished=time.perf_counter()
            row.update(total=finished-start,query_embedding=embedded-start,retriever=searched-embedded,prompt=finished-searched,
                       context_hash=br.get_query_diagnostics()["retrieval_context_hash"],prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                       diagnostics=br.get_query_diagnostics())
            row["unique_context_texts"]=len(set(row.pop("context_texts")))
            row["query_sha256"]=hashlib.sha256(row.pop("query").encode()).hexdigest()
            return row

        modes={}
        try:
            with threadpool_limits(limits=1):
                run(examples[0],"normal")
                print(f"{name}: original 100-query local control",flush=True)
                modes["normal"]=[run(x,"normal") for x in examples]
                br._semantic_filter_pair_ids=semantic;br.local_contexts=local;br.embedding_to_lsh_signature=signature
                br._recognize_entities=recognize;br._forest_node_maps=maps;native.cuckoo_lookup_pair_ids=lookup
                adapter.model.encode=encode
                profiled=instrument(original_retrieve,br.__dict__,mark)
                br.retrieve_bridge_context=profiled
                print(f"{name}: profiling original 100-query retrieval",flush=True)
                modes["profiled"]=[run(x,"profiled") for x in examples]
                assert all(a["prompt_hash"]==b["prompt_hash"] for a,b in zip(modes["normal"],modes["profiled"]))
                ordered=sorted(range(len(examples)),key=lambda i:len(modes["profiled"][i]["diagnostics"]["entities"]))
                selected=[ordered[round(i*(len(ordered)-1)/19)] for i in range(20)]
                for mode in ("memo","memo_maps","batched_maps"):
                    print(f"{name}: diagnostic-only {mode}, 20 entity-count-stratified queries",flush=True)
                    modes[mode]=[run(examples[i],mode) for i in selected]
                for mode in ("memo","memo_maps","batched_maps"):
                    for i,row in zip(selected,modes[mode]):row["same_prompt_as_control"]=row["prompt_hash"]==modes["normal"][i]["prompt_hash"]
        finally:
            br.retrieve_bridge_context=original_retrieve;adapter.model.encode=original_encode
            for key,value in originals.items():setattr(br,key,value)
            native.cuckoo_lookup_pair_ids=original_lookup
            adapter.close()
        normal=modes["normal"];profile=modes["profiled"]
        phase_names=sorted({key for r in profile for key in r["phases"]})
        mean=lambda rows,key:statistics.mean(r[key] for r in rows)
        summary={"dataset":name,"questions":100,"forest_nodes":len(full_nodes),"forest_trees":len(adapter.forest),
                 "mean_total":mean(normal,"total"),"profiled_mean_total":mean(profile,"total"),
                 "profile_overhead_ratio":mean(profile,"total")/mean(normal,"total")-1,
                 "query_embedding":mean(profile,"query_embedding"),"prompt":mean(profile,"prompt"),
                 "phases":{key:statistics.mean(r["phases"].get(key,0.) for r in profile) for key in phase_names},
                 "context_encode_time":mean(profile,"context_encode_time"),"context_window_time":mean(profile,"context_window_time"),
                 "signature_time":mean(profile,"signature_time"),"cuckoo_lookup_time":mean(profile,"cuckoo_lookup_time"),
                 "mean_encoder_calls":mean(profile,"actual_context_encode_calls"),
                 "mean_encoded_context_texts":mean(profile,"actual_context_encoded_texts"),
                 "mean_unique_context_texts":mean(profile,"unique_context_texts"),
                 "mean_entities":statistics.mean(len(r["diagnostics"]["entities"]) for r in profile),
                 "mean_raw_entity_abstract_pairs":statistics.mean(r["diagnostics"]["raw_entity_abstract_pairs"] for r in profile),
                 "mean_retained_entity_abstract_pairs":statistics.mean(r["diagnostics"]["retained_entity_abstract_pairs"] for r in profile),
                 "mean_candidate_chunks":statistics.mean(r["diagnostics"]["candidate_chunk_count"] for r in profile),
                 "probes":{"control20":{"mean_total":statistics.mean(normal[i]["total"] for i in selected)}},
                 "normal_vs_profile_all_prompt_hashes_equal":True}
        for mode in ("memo","memo_maps","batched_maps"):
            rows=modes[mode];summary["probes"][mode]={"questions":20,"mean_total":mean(rows,"total"),
                "mean_context_encoder_calls":mean(rows,"actual_context_encode_calls"),"identical_prompts":sum(r["same_prompt_as_control"] for r in rows)}
        write(OUT / f"{name}_profile_rows.json",modes)
        report["datasets"].append(summary);write(OUT / "report.json",report)
        print(json.dumps(summary,ensure_ascii=False),flush=True)
        del adapter
    assert all(sha(Path(p))==h for p,h in protected.items())
    assert network[0]==0
    report.update(passed=True,network_attempts=network[0],production_sources_and_results_unchanged=True)
    write(OUT / "report.json",report)
    print("DIAGNOSIS_COMPLETE api_calls=0",flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
