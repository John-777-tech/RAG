"""Versioned weighted-summary index; prior indexes are read-only reuse sources."""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from rag_base.bridge_enhancements import BRIDGE_INDEX_VERSION, BridgeConfig, adaptive_chunk_groups, fixed_chunk_groups
from rag_base.entity_context import EntityImportance, register_scorer, source_name


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_entities(source):
    path = Path(str(source) + ".txt")
    if not path.is_file():
        raise FileNotFoundError(path)
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _source_metadata(source, chunks):
    path = Path(source)
    metadata = json.loads(path.with_name(path.stem + "_metadata.json").read_text())
    mapping = {name: values for name, values in metadata["file_chunks_map"].items() if not name.startswith("__")}
    # The prepared chunk-file parser strips boundary whitespace. Match exactly
    # that representation while retaining all internal whitespace and content.
    flattened = [chunk.strip() for values in mapping.values() for chunk in values]
    if flattened != chunks:
        raise RuntimeError("Source boundaries do not match prepared chunk order")
    records = []
    for filename, values in mapping.items():
        folder = str(Path(filename).parent)
        for _ in values:
            records.append({"source_file": filename, "subfolder_path": "" if folder == "." else folder,
                            "source_id": "S" + hashlib.sha256(filename.encode()).hexdigest()[:12]})
    return records


def _raw_vectors_and_groups(chunks, records, model, work, config):
    import numpy as np
    from lab_1806_vec_db import VecDB
    vector_path = work / "raw_vectors.npy"
    group_path = work / "groups.json"
    if vector_path.exists() and group_path.exists():
        return np.load(vector_path, mmap_mode="r"), json.loads(group_path.read_text())
    dim = model.get_sentence_embedding_dimension()
    vectors = np.lib.format.open_memmap(vector_path, mode="w+", dtype=np.float32, shape=(len(chunks), dim))
    groups = []
    reuse = os.getenv("BRIDGE_REUSE_VECTOR_KEY")
    if reuse:
        if (not config.adaptive_window or (config.min_window, config.max_window, config.window_similarity_threshold) != (2, 8, 0.58)
                or os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2") != "sentence-transformers/all-MiniLM-L6-v2"):
            raise RuntimeError("Prior vector/group reuse requires the unchanged MiniLM and adaptive-window policy")
        previous_path = Path("vec_db_cache") / (reuse + ".db")
        if not previous_path.is_dir():
            raise FileNotFoundError(previous_path)
        previous = VecDB(str(previous_path))
        seen = set()
        for vector, metadata in previous.extract_data(previous.get_all_keys()[0]):
            meta = dict(metadata)
            if meta.get("type") == "raw_chunk":
                index = int(meta["chunk_id"])
                if meta["content"] != chunks[index]:
                    raise RuntimeError("Previous raw-vector corpus mismatch")
                vectors[index] = vector
                seen.add(index)
            elif meta.get("type") == "tree_node":
                groups.append((int(meta["pair_id"]), ast.literal_eval(meta["chunk_ids"])))
        if seen != set(range(len(chunks))):
            raise RuntimeError("Incomplete raw-vector reuse source")
        groups = [ids for _, ids in sorted(groups)]
        del previous
        print(f"Reused {len(chunks)} raw vectors and {len(groups)} adaptive groups from prior Ours", flush=True)
    else:
        from tqdm import tqdm
        for start in tqdm(range(0, len(chunks), 128), desc="Encode raw chunks", unit="batch"):
            vectors[start:start + 128] = model.encode(chunks[start:start + 128], normalize_embeddings=True, batch_size=64)
        segments = []
        for index, record in enumerate(records):
            if not segments or records[segments[-1][-1]]["source_file"] != record["source_file"]:
                segments.append([])
            segments[-1].append(index)
        for segment in segments:
            local = adaptive_chunk_groups(vectors[segment], min_window=config.min_window, max_window=config.max_window,
                                          similarity_threshold=config.window_similarity_threshold) if config.adaptive_window else fixed_chunk_groups(len(segment), config.chunks_per_abstract)
            groups.extend([[segment[i] for i in group] for group in local])
    flattened = [index for group in groups for index in group]
    if flattened != list(range(len(chunks))):
        raise RuntimeError("Adaptive groups do not cover the corpus exactly once in order")
    if any(len({records[i]["source_file"] for i in group}) != 1 for group in groups):
        raise RuntimeError("An abstract crosses source boundaries")
    vectors.flush()
    write_json(group_path, groups)
    return vectors, groups


def load_or_build_weighted_index(key, source, entities_file_name, chunks_per_node=5):
    import numpy as np
    from lab_1806_vec_db import VecDB
    from rag_base.build_index import collect_chunks, generate_abstracts_batch_concurrent
    from rag_base.embed_model import get_embed_model
    config = BridgeConfig.from_env()
    config.validate()
    index_path = Path("vec_db_cache") / (key + ".db")
    work = Path("work/v4_build") / key
    work.mkdir(parents=True, exist_ok=True)
    index_path.mkdir(parents=True, exist_ok=True)
    importance_path = work / "importance.json.gz"
    context_path = work / "entity_context.sqlite"
    os.environ["BRIDGE_IMPORTANCE_MODEL"] = str(importance_path.resolve())
    os.environ["BRIDGE_CONTEXT_INDEX_PATH"] = str(context_path.resolve())
    source = Path(source)
    expected = {"index_version": BRIDGE_INDEX_VERSION, "source_hash": file_hash(source),
                "source_metadata_hash": file_hash(source.with_name(source.stem + "_metadata.json")),
                "entities_hash": file_hash(str(entities_file_name) + ".txt"), "config": asdict(config),
                "encoder": os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"),
                "summary_model": os.getenv("MODEL_NAME"), "endpoint": os.getenv("BASE_URL")}
    manifest_path = index_path / "semantic_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("identity") != expected:
            raise RuntimeError("Semantic index identity mismatch; use a new versioned index key")
        if manifest.get("complete"):
            db = VecDB(str(index_path))
            if db.get_len("default_table") != manifest["records"]:
                raise RuntimeError("Semantic index record count mismatch")
            return db
    write_json(manifest_path, {"identity": expected, "complete": False})
    chunks = collect_chunks(str(source))
    records = _source_metadata(source, chunks)
    model = get_embed_model()
    raw_vectors, groups = _raw_vectors_and_groups(chunks, records, model, work, config)
    cores_path = work / "group_importance.json.gz"
    if importance_path.exists() and cores_path.exists():
        scorer = EntityImportance.load(importance_path)
        with gzip.open(cores_path, "rt") as stream:
            cores = json.load(stream)
    else:
        scorer = EntityImportance(_read_entities(entities_file_name))
        cores = scorer.fit_groups(chunks, groups, threshold=config.entity_score_threshold, limit=config.entity_priority_limit)
        scorer.save(importance_path)
        with gzip.open(cores_path, "wt") as stream:
            json.dump(cores, stream)
    register_scorer(importance_path, scorer)
    summaries_path = work / "leaf_summaries.json"
    if summaries_path.exists():
        summaries = json.loads(summaries_path.read_text())
    else:
        summaries = generate_abstracts_batch_concurrent(
            [tuple(chunks[i] for i in group) for group in groups], model_name=os.environ["MODEL_NAME"],
            max_workers=int(os.getenv("BRIDGE_INDEX_WORKERS", "16")), retry_times=3,
            entity_priorities_list=cores,
        )
        write_json(summaries_path, summaries)
    if len(summaries) != len(groups) or any(not text.strip() for text in summaries):
        raise RuntimeError("Incomplete weighted summaries")
    leaf_path = work / "leaf_vectors.npy"
    progress_path = work / "leaf_vector_progress.json"
    summary_hash = hashlib.sha256(json.dumps(summaries, ensure_ascii=False).encode()).hexdigest()
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if progress and progress["summary_hash"] != summary_hash:
        raise RuntimeError("Summary embedding checkpoint mismatch")
    leaf_vectors = np.lib.format.open_memmap(leaf_path, mode="r+" if progress else "w+", dtype=np.float32,
                                           shape=(len(groups), model.get_sentence_embedding_dimension()))
    from tqdm import tqdm
    for start in tqdm(range(progress.get("next", 0), len(groups), 128), desc="Encode weighted summaries", unit="batch"):
        end = min(start + 128, len(groups))
        leaf_vectors[start:end] = model.encode(summaries[start:end], normalize_embeddings=True, batch_size=64)
        leaf_vectors.flush()
        write_json(progress_path, {"summary_hash": summary_hash, "next": end})
    chunk_to_group = {}
    for pair_id, group in enumerate(groups):
        for i in group:
            chunk_to_group[i] = pair_id
    db = VecDB(str(index_path))
    db.create_table_if_not_exists("default_table", model.get_sentence_embedding_dimension())
    total = len(chunks) + len(groups)
    completed = db.get_len("default_table")
    if completed > total:
        raise RuntimeError("Unexpected records in partial semantic index")
    for start in tqdm(range(completed, total, 256), desc="Write weighted index", unit="batch"):
        vectors, metadata = [], []
        for index in range(start, min(start + 256, total)):
            if index < len(chunks):
                text = chunks[index]
                meta = {"type": "raw_chunk", "chunk_id": index, "bridge_leaf_id": chunk_to_group[index], **records[index]}
                vector = raw_vectors[index]
            else:
                pair_id = index - len(chunks)
                text = summaries[pair_id]
                meta = {"type": "tree_node", "pair_id": pair_id, "chunk_ids": groups[pair_id],
                        "covered_chunks": groups[pair_id], "group_size": len(groups[pair_id]),
                        "entity_importance": json.dumps(cores[pair_id], ensure_ascii=False), **records[groups[pair_id][0]]}
                vector = leaf_vectors[pair_id]
            meta.update(bridge_index_version=BRIDGE_INDEX_VERSION, content=text, title=text[:200])
            vectors.append(vector.tolist())
            metadata.append({name: str(value) for name, value in meta.items()})
        db.batch_add("default_table", vectors, metadata)
    db.force_save()
    write_json(manifest_path, {"identity": expected, "complete": True, "records": total, "raw_chunks": len(chunks),
                               "leaf_abstracts": len(groups), "importance_model": str(importance_path.resolve()),
                               "context_index": str(context_path.resolve()), "weighted_entity_links": sum(map(len, cores))})
    return db


def build_contextual_entity_mapping(vec_db, table_name, forest, entities_list, cache_file_path, config):
    import pickle
    from rag_base.entity_context import ContextFingerprintIndex, load_scorer, local_contexts, normalize_entity
    from rag_base.embed_model import get_embed_model
    from trag_tree.set_cuckoo_abstract_addresses import update_cuckoo_filter_with_abstract_addresses
    scorer = load_scorer(os.environ["BRIDGE_IMPORTANCE_MODEL"])
    encoder = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    store = ContextFingerprintIndex(os.environ["BRIDGE_CONTEXT_INDEX_PATH"], encoder=encoder,
                                    bits=config.semantic_signature_bits, max_chars=config.context_max_chars)
    store.connection.execute("INSERT OR REPLACE INTO metadata VALUES('complete','false')")
    store.connection.commit()
    raw = {}
    for vector, metadata in vec_db.extract_data(table_name):
        meta = dict(metadata)
        text = meta.get("content", "")
        if meta.get("type") == "raw_chunk":
            raw[int(meta["chunk_id"])] = meta
        if text and len(text) <= config.context_max_chars:
            store.seed_context(text, vector)
    store.connection.commit()
    nodes = [node for tree in forest for node in tree.get_all_nodes().values()]
    mapping, pairs, contexts = {}, [], {}
    retained_priorities = total_priorities = unsupported = 0
    for node in nodes:
        if node.is_internal:
            scores = scorer.rank_texts([node.get_content()], config.entity_score_threshold, config.entity_priority_limit)
        else:
            scores = node.meta.get("entity_importance")
            if scores is None:
                raise RuntimeError("Leaf abstract lacks pre-summary entity importance")
            if isinstance(scores, str):
                scores = json.loads(scores)
            total_priorities += len(scores)
        node.entities = []
        node.entity_scores = {}
        node.entity_context_signatures = {}
        for entity, score in scores.items():
            entity = normalize_entity(entity)
            if score < config.entity_score_threshold:
                continue
            spans = [(f"A{node.get_pair_id()}", span) for span in local_contexts(node.get_content(), entity, max_chars=config.context_max_chars)]
            if not node.is_internal and spans:
                retained_priorities += 1
            if not spans and not node.is_internal:
                for chunk_id in node.get_chunk_ids():
                    spans.extend((f"C{chunk_id}", span) for span in local_contexts(raw[chunk_id]["content"], entity, max_chars=config.context_max_chars, limit=2 - len(spans)))
                    if len(spans) >= 2:
                        break
            if not spans:
                unsupported += 1
                continue
            node.add_entity(entity, score=float(score))
            mapping.setdefault(entity, []).append(node)
            for ordinal, (source_id, span) in enumerate(spans[:2]):
                context_hash = store.context_hash(span["text"])
                contexts[context_hash] = span["text"]
                pairs.append((entity, node.get_pair_id(), ordinal, context_hash, source_id, span["start"], span["end"], float(score)))
        node.meta["entity_importance"] = dict(node.entity_scores)
    print(f"Entity context links: {len(pairs)} windows; {len(contexts)} unique local texts", flush=True)
    model = get_embed_model()
    store.ensure_contexts(contexts.values(), model)
    store.replace_pairs(pairs)
    signatures = store.load_signatures()
    for entity, associated in mapping.items():
        associated.sort(key=lambda n: (-n.get_entity_score(entity), n.get_pair_id()))
        for node in associated:
            node.entity_context_signatures = signatures.get(node.get_pair_id(), {})
            if not node.entity_context_signatures.get(entity):
                raise RuntimeError("Incomplete persistent (entity, abstract) fingerprint")
    print("Persist internal-node vectors for future query warmup", flush=True)
    store.save_node_vectors(nodes, model)
    statistics = {**store.statistics(), "mapped_entities": len(mapping),
                  "weighted_abstract_links": sum(map(len, mapping.values())),
                  "unsupported_links_dropped": unsupported, "priority_entities": total_priorities,
                  "priority_entities_preserved_in_leaf_text": retained_priorities}
    store.connection.execute("INSERT OR REPLACE INTO metadata VALUES('complete','true')")
    store.connection.commit()
    store.close()
    addresses = {entity: [node.get_pair_id() for node in associated] for entity, associated in mapping.items()}
    inserted = update_cuckoo_filter_with_abstract_addresses(addresses)
    statistics["native_cuckoo_entities"] = inserted
    write_json(Path(os.environ["BRIDGE_CONTEXT_INDEX_PATH"]).with_suffix(".report.json"), statistics)
    if cache_file_path:
        path = Path(cache_file_path)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            pickle.dump({"abstract_forest": forest, "entity_to_abstract_map": mapping,
                         "entity_abstract_address_map": addresses, "entities_count": len(entities_list),
                         "bridge_index_version": BRIDGE_INDEX_VERSION, "abstract_forest_only": False,
                         "context_policy": "entity-local-window-v1", "context_statistics": statistics,
                         "context_index": os.environ["BRIDGE_CONTEXT_INDEX_PATH"]}, stream)
        temporary.replace(path)
    print(f"Weighted entity-context index complete: {statistics}", flush=True)
    return forest, mapping, addresses
