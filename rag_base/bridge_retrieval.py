"""Online retrieval for the entity -> abstract -> chunk bridge."""

from __future__ import annotations

from dataclasses import dataclass, field
from contextvars import ContextVar
from threading import Lock
from typing import Callable, Iterable, Mapping, Sequence
from unicodedata import normalize
import os

from rag_base.bridge_enhancements import (
    BridgeConfig,
    QueryTraversalPlan,
    classify_query_traversal,
    cosine_similarity,
    cosine_similarity_batch,
    embedding_to_lsh_signature,
    expand_nodes_bounded,
    fixed_query_traversal,
    normalized_hamming_distance,
    warm_cosine_vectors,
)
from rag_base.entity_context import informative_entity, local_contexts, normalize_entity, source_name


def _vector_to_list(vector) -> list[float]:
    if vector is None:
        return []
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(value) for value in vector]


def _as_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _path_matches(value: str, requested: str | None) -> bool:
    if not requested:
        return True
    if not value:
        return False
    import os

    left = os.path.normpath(value)
    right = os.path.normpath(requested)
    return (
        left == right
        or left.startswith(right + os.sep)
        or right.startswith(left + os.sep)
    )


@dataclass
class BridgeRecordCache:
    chunks: dict[int, dict] = field(default_factory=dict)
    abstracts: dict[int, dict] = field(default_factory=dict)
    cosine_vectors: dict = field(default_factory=dict)


_DB_CACHE: dict[tuple[int, str], BridgeRecordCache] = {}
_DB_CACHE_LOCK = Lock()
_FOREST_EMBEDDINGS: dict[tuple[int, int], list[float]] = {}
_FOREST_EMBEDDINGS_LOCK = Lock()
_FOREST_SIGNATURES: dict[tuple[int, int, int], int] = {}
_FOREST_SIGNATURES_LOCK = Lock()
_FOREST_MAPS: dict[int, "ForestNodeMaps"] = {}
_FOREST_MAPS_LOCK = Lock()
_QUERY_DIAGNOSTICS = ContextVar("bridge_query_diagnostics", default=None)


def get_query_diagnostics() -> dict | None:
    return _QUERY_DIAGNOSTICS.get()


def warm_bridge_forest(forest, record_cache, embed_model, *, prepare_fast_cache=True) -> None:
    """Encode summaries and cache signatures before timed queries start."""
    _, nodes = _forest_node_maps(forest)
    # Prepare the corpus's known source scopes as part of index loading.
    for scope in dict.fromkeys((getattr(node, "meta", {}) or {}).get("subfolder_path", "") for node in nodes):
        if scope:
            _forest_node_maps(forest, scope)
    missing = [node for node in nodes if node.get_pair_id() not in record_cache.abstracts]
    config = BridgeConfig.from_env()
    if config.contextual_fingerprints:
        import hashlib
        import os
        import sqlite3
        from pathlib import Path
        import numpy as np
        path = Path(os.environ["BRIDGE_CONTEXT_INDEX_PATH"])
        if not path.is_file():
            raise RuntimeError("Persistent entity-context index is missing")
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
            complete = connection.execute("SELECT value FROM metadata WHERE key='complete'").fetchone()
            if not complete or complete[0] != "true":
                raise RuntimeError("Persistent entity-context index is incomplete")
            stored = {node_id: (digest, vector) for node_id, digest, vector in connection.execute("SELECT node_id,content_hash,vector FROM node_vectors")}
        with _FOREST_EMBEDDINGS_LOCK:
            for node in missing:
                record = stored.get(node.get_pair_id())
                if record is None or record[0] != hashlib.sha256(node.get_content().encode()).hexdigest():
                    raise RuntimeError("Persistent internal-summary embedding mismatch")
                _FOREST_EMBEDDINGS[(id(node), id(embed_model))] = np.frombuffer(record[1], dtype=np.float32).tolist()
        if any(not getattr(node, "entity_context_signatures", {}).get(entity) for node in nodes for entity in node.entity_scores):
            raise RuntimeError("Missing persistent entity-conditioned abstract fingerprint")
        print(f"Loaded {len(missing)} persisted internal vectors and validated entity-context fingerprints", flush=True)
    elif missing:
        print(f"预热内部摘要向量: {len(missing)} 个节点（不计入查询耗时）", flush=True)
        vectors = embed_model.encode([node.get_content() for node in missing], normalize_embeddings=True, batch_size=64)
        with _FOREST_EMBEDDINGS_LOCK:
            for node, vector in zip(missing, vectors):
                _FOREST_EMBEDDINGS[(id(node), id(embed_model))] = _vector_to_list(vector)
    bits = config.semantic_signature_bits
    if not config.contextual_fingerprints:
        print(f"预计算语义签名: {len(nodes)} 个节点，{bits} bits", flush=True)
        for node in nodes:
            _node_signature(node, record_cache, embed_model, bits)
    print("预热批量相似度向量缓存", flush=True)
    warm_cosine_vectors(
        (record["embedding"] for record in record_cache.chunks.values()),
        record_cache.cosine_vectors,
    )
    warm_cosine_vectors(
        (_node_embedding(node, record_cache, embed_model) for node in nodes),
        record_cache.cosine_vectors,
    )
    if prepare_fast_cache and config.contextual_fingerprints and config.adaptive_traversal and config.semantic_min_keep == 0:
        from rag_base.bridge_query_fast import warm_fast_query_cache
        warm_fast_query_cache(forest, nodes, record_cache, embed_model, _node_embedding)
    print("查询向量与语义签名预热完成", flush=True)


def clear_bridge_retrieval_caches() -> None:
    from rag_base.bridge_query_fast import clear_fast_query_caches
    clear_fast_query_caches()
    with _DB_CACHE_LOCK:
        _DB_CACHE.clear()
    with _FOREST_EMBEDDINGS_LOCK:
        _FOREST_EMBEDDINGS.clear()
    with _FOREST_SIGNATURES_LOCK:
        _FOREST_SIGNATURES.clear()
    with _FOREST_MAPS_LOCK:
        _FOREST_MAPS.clear()


def get_bridge_record_cache(db, table_name: str) -> BridgeRecordCache:
    """Scan the DB once, then serve all per-query candidate lookups by ID."""

    key = (id(db), table_name)
    with _DB_CACHE_LOCK:
        cached = _DB_CACHE.get(key)
        if cached is not None:
            return cached

    built = BridgeRecordCache()
    for vector, metadata in db.extract_data(table_name):
        record = dict(metadata)
        record["embedding"] = _vector_to_list(vector)
        if record.get("type") == "raw_chunk":
            chunk_id = _as_int(record.get("chunk_id"))
            if chunk_id is not None:
                built.chunks[chunk_id] = record
        elif record.get("type") == "tree_node":
            pair_id = _as_int(record.get("pair_id"))
            if pair_id is not None:
                built.abstracts[pair_id] = record

    with _DB_CACHE_LOCK:
        return _DB_CACHE.setdefault(key, built)


@dataclass
class ForestNodeMaps:
    # Retain the owner so that Python cannot reuse its id for a different forest.
    # Forest topology and source metadata are immutable while this cache is live.
    forest: object
    pair_to_node: dict[int, object]
    all_nodes: list[object]
    source_groups: dict[str, list[tuple[int, object]]]
    scopes: dict[str, tuple[dict[int, object], list[object]]] = field(default_factory=dict)


def _build_forest_node_maps(forest: Iterable[object]) -> ForestNodeMaps:
    pair_to_node: dict[int, object] = {}
    all_nodes: list[object] = []
    source_groups: dict[str, list[tuple[int, object]]] = {}
    seen: set[int] = set()
    for tree in forest or []:
        for node in tree.get_all_nodes().values():
            if id(node) in seen:
                continue
            seen.add(id(node))
            all_nodes.append(node)
            pair_to_node[node.get_pair_id()] = node
            path = (getattr(node, "meta", {}) or {}).get("subfolder_path", "")
            if path:
                source_groups.setdefault(os.path.normpath(path), []).append((len(all_nodes) - 1, node))
    return ForestNodeMaps(forest, pair_to_node, all_nodes, source_groups)


def _forest_node_maps(forest: Iterable[object], subfolder_path: str | None = None) -> tuple[dict[int, object], list[object]]:
    """Reuse static maps; clear caches after modifying/replacing an index.

    Known scopes are warmed with the index. An unseen parent/child scope only
    checks source groups, without scanning every abstract again. Preserve the
    original forest order and the existing ancestor/descendant path semantics.
    """
    key = id(forest)
    with _FOREST_MAPS_LOCK:
        cached = _FOREST_MAPS.get(key)
        if cached is None:
            cached = _build_forest_node_maps(forest)
            _FOREST_MAPS[key] = cached
        if not subfolder_path:
            return cached.pair_to_node, cached.all_nodes
        scope = os.path.normpath(subfolder_path)
        if scope not in cached.scopes:
            positioned = [item for path, group in cached.source_groups.items()
                          if _path_matches(path, scope) for item in group]
            positioned.sort(key=lambda item: item[0])
            nodes = [node for _, node in positioned]
            cached.scopes[scope] = ({node.get_pair_id(): node for node in nodes}, nodes)
        return cached.scopes[scope]


def _recognize_entities(query: str, nlp) -> list[str]:
    if nlp is None:
        return []
    doc = nlp(query.casefold().strip())
    entities: list[str] = []
    seen: set[str] = set()
    for entity in doc.ents:
        if getattr(entity, "label_", None) != "EXTRA":
            continue
        normalized = normalize_entity(entity.text)
        if normalized and informative_entity(normalized) and normalized not in seen:
            seen.add(normalized)
            entities.append(normalized)
    return entities


def _encode_one(embed_model, text: str) -> list[float]:
    encoded = embed_model.encode([text], normalize_embeddings=True)
    return _vector_to_list(encoded[0])


def _node_embedding(
    node,
    record_cache: BridgeRecordCache,
    embed_model,
) -> list[float]:
    pair_id = node.get_pair_id()
    record = record_cache.abstracts.get(pair_id)
    if record and record.get("embedding"):
        return record["embedding"]
    key = (id(node), id(embed_model))
    with _FOREST_EMBEDDINGS_LOCK:
        cached = _FOREST_EMBEDDINGS.get(key)
    if cached is not None:
        return cached
    encoded = _encode_one(embed_model, node.get_content())
    with _FOREST_EMBEDDINGS_LOCK:
        _FOREST_EMBEDDINGS[key] = encoded
    return encoded


def _node_signature(node, record_cache, embed_model, bits: int) -> int:
    key = (id(node), id(embed_model), bits)
    with _FOREST_SIGNATURES_LOCK:
        cached = _FOREST_SIGNATURES.get(key)
    if cached is not None:
        return cached
    signature = embedding_to_lsh_signature(
        _node_embedding(node, record_cache, embed_model), bits=bits
    )
    with _FOREST_SIGNATURES_LOCK:
        return _FOREST_SIGNATURES.setdefault(key, signature)


def _query_context_signatures(query, entities, embed_model, config, *, query_embedding=None, query_embedding_normalized=False):
    """Encode each distinct local query text once, in one batched request.

    This dictionary lives for one query only: no vectors leak between queries,
    encoders or fingerprint configurations. Document-side signatures stay in
    the existing persistent index. Reuse the initial Query vector only when
    the caller explicitly certifies the same encoder/normalization policy.
    """
    texts_by_entity = {
        entity: [window["text"] for window in local_contexts(query, entity, max_chars=config.context_max_chars)]
        for entity in entities
    }
    texts = list(dict.fromkeys(text for windows in texts_by_entity.values() for text in windows))
    if not texts:
        return {entity: [] for entity in texts_by_entity}
    missing = [text for text in texts if not (query_embedding_normalized and query_embedding is not None and text == query)]
    embeddings = embed_model.encode(missing, normalize_embeddings=True) if missing else []
    signatures = {text: embedding_to_lsh_signature(_vector_to_list(vector), bits=config.semantic_signature_bits)
                  for text, vector in zip(missing, embeddings)}
    if len(missing) != len(texts):
        signatures[query] = embedding_to_lsh_signature(_vector_to_list(query_embedding), bits=config.semantic_signature_bits)
    return {entity: [signatures[text] for text in windows] for entity, windows in texts_by_entity.items()}


def _semantic_filter_pair_ids(
    query: str,
    entity: str,
    pair_ids: Sequence[int],
    pair_to_node: Mapping[int, object],
    record_cache: BridgeRecordCache,
    embed_model,
    config: BridgeConfig,
    query_signatures: Sequence[int] | None = None,
) -> list[int]:
    if not pair_ids:
        return []
    if config.contextual_fingerprints:
        if query_signatures is None:
            query_signatures = _query_context_signatures(query, [entity], embed_model, config)[entity]
        if not query_signatures:
            return []
    else:
        query_embedding = _encode_one(embed_model, f"{query}\nEntity: {entity}")
        query_signatures = [embedding_to_lsh_signature(query_embedding, bits=config.semantic_signature_bits)]
    scored: list[tuple[float, int]] = []
    for pair_id in pair_ids:
        node = pair_to_node.get(pair_id)
        if node is None:
            continue
        if config.contextual_fingerprints:
            signatures = getattr(node, "entity_context_signatures", {}).get(entity)
            if not signatures:
                if entity in node.entity_scores:
                    raise RuntimeError(f"Missing entity-local fingerprint: entity={entity!r}, abstract={pair_id}")
                # A Cuckoo fingerprint collision is rejected by the context stage.
                continue
        else:
            signatures = [_node_signature(node, record_cache, embed_model, config.semantic_signature_bits)]
        distance = min(normalized_hamming_distance(query_signature, signature, bits=config.semantic_signature_bits)
                       for query_signature in query_signatures for signature in signatures)
        # Entity importance is a second signal, not a replacement for context.
        importance = node.get_entity_score(entity, default=1.0)
        adjusted_distance = distance + 0.10 * (1.0 - importance)
        scored.append((adjusted_distance, pair_id))

    scored.sort()
    selected = [
        pair_id
        for distance, pair_id in scored
        if distance <= config.semantic_hamming_threshold
    ]
    if len(selected) < config.semantic_min_keep:
        selected = [pair_id for _, pair_id in scored[:config.semantic_min_keep]]
    return selected


def _fallback_abstract_nodes(
    query_embedding: Sequence[float],
    all_nodes: Sequence[object],
    record_cache: BridgeRecordCache,
    embed_model,
    count: int,
) -> list[object]:
    # Prefer actual middle-level summaries; fall back to leaves for shallow trees.
    middle = [
        node
        for node in all_nodes
        if getattr(node, "is_internal", False)
        and node.get_parent() is not None
        and node.get_level() == 1
    ]
    candidates = middle or [node for node in all_nodes if node.get_level() == 0]
    similarities = cosine_similarity_batch(
        query_embedding,
        [_node_embedding(node, record_cache, embed_model) for node in candidates],
        cache=record_cache.cosine_vectors,
    )
    scored = list(zip(similarities, candidates))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [node for _, node in scored[:count]]


def _source_fields(metadata):
    import hashlib
    import os
    filename = source_name(metadata)
    if not filename and os.getenv("BRIDGE_STRICT_PROVENANCE") == "1":
        raise RuntimeError("Retrieved evidence lacks a source file")
    source_id = metadata.get("source_id") or ("S" + hashlib.sha256(filename.encode()).hexdigest()[:12] if filename else "unspecified")
    return str(source_id), filename or "unspecified"


def _format_abstract(node):
    source_id, filename = _source_fields(getattr(node, "meta", {}) or {})
    return f"[Abstract ID: A{node.get_pair_id()} | level: {node.get_level()} | source ID: {source_id} | file: {filename}]\n{node.get_content().strip()}"


def _guided_expansion(starts, plan, query_embedding, record_cache, embed_model, config, *, allowed_node_ids=None):
    ordered = {id(node): node for node in starts}
    factual = dict(ordered)
    actual = {"up": 0, "down": 0}
    def scores(nodes):
        return cosine_similarity_batch(query_embedding, [_node_embedding(n, record_cache, embed_model) for n in nodes], cache=record_cache.cosine_vectors)
    seed_scores = scores(starts)
    for direction, budget in [("up", plan.up_depth), ("down", plan.down_depth)]:
        frontier = list(starts)
        seen = {id(node) for node in starts}
        previous_best = max(seed_scores, default=0.0)
        for step in range(1, budget + 1):
            neighbors = {}
            for node in frontier:
                related = [node.get_parent()] if direction == "up" else node.get_children()
                for candidate in related:
                    if (candidate is not None and id(candidate) not in seen
                            and (allowed_node_ids is None or id(candidate) in allowed_node_ids)):
                        neighbors[id(candidate)] = candidate
            candidates = list(neighbors.values())
            if not candidates:
                break
            ranked = sorted(zip(scores(candidates), candidates), key=lambda item: (-item[0], item[1].get_pair_id()))
            cutoff = max(config.traversal_similarity_floor, previous_best - config.traversal_score_drop)
            accepted = [(score, node) for score, node in ranked if score >= cutoff][:config.expansion_beam]
            if not accepted:
                break
            actual[direction] = step
            previous_best = accepted[0][0]
            frontier = [node for _, node in accepted]
            for node in frontier:
                seen.add(id(node))
                ordered[id(node)] = node
                if direction == "down":
                    factual[id(node)] = node
    return list(ordered.values()), list(factual.values()), actual


def _bounded_fact_ids(nodes, query_embedding, record_cache, embed_model, budget):
    similarities = cosine_similarity_batch(query_embedding, [_node_embedding(n, record_cache, embed_model) for n in nodes], cache=record_cache.cosine_vectors)
    ranked = sorted(zip(similarities, nodes), key=lambda item: (item[1].get_level(), -item[0], item[1].get_pair_id()))
    selected, skipped = set(), 0
    for _, node in ranked:
        additional = {int(i) for i in node.get_chunk_ids()} - selected
        if len(selected) + len(additional) <= budget:
            selected.update(additional)
        else:
            skipped += 1
    return selected, skipped


def _rank_abstracts_for_prompt(
    query_embedding: Sequence[float],
    nodes: Sequence[object],
    record_cache: BridgeRecordCache,
    embed_model,
    limit: int,
) -> tuple[list[str], list[str]]:
    unique = list({id(node): node for node in nodes}.values())
    similarities = cosine_similarity_batch(
        query_embedding,
        [_node_embedding(node, record_cache, embed_model) for node in unique],
        cache=record_cache.cosine_vectors,
    )
    scored = list(zip(similarities, unique))
    scored.sort(key=lambda item: item[0], reverse=True)
    global_context: list[str] = []
    relational_context: list[str] = []
    for _, node in scored:
        content = _format_abstract(node)
        if not content:
            continue
        if getattr(node, "is_internal", False) and node.get_level() >= 2:
            if len(global_context) < limit:
                global_context.append(content)
        elif len(relational_context) < limit:
            relational_context.append(content)
    return global_context, relational_context


@dataclass
class BridgeRetrievalResult:
    chunks: list[dict]
    global_abstracts: list[str]
    relational_abstracts: list[str]
    entities: list[str]
    plan: QueryTraversalPlan
    used_fallback: bool = False
    candidate_chunk_count: int = 0


def retrieve_bridge_context(
    *,
    query: str,
    query_embedding: Sequence[float],
    db,
    table_name: str,
    forest: Sequence[object],
    nlp,
    embed_model,
    k: int,
    max_hierarchy_depth: int | None = None,
    subfolder_path: str | None = None,
    source_files: Iterable[str] | None = None,
    config: BridgeConfig | None = None,
    lookup_pair_ids: Callable[[str], Sequence[int]] | None = None,
    debug: bool = False,
    query_embedding_normalized: bool = False,
    shared_context=None,
    shared_routing=None,
    context_batch_size: int = 1,
    include_abstracts: bool = True,
) -> BridgeRetrievalResult:
    """Execute the adaptive bridge; callers may certify same-model normalized Query vectors."""

    config = config or BridgeConfig.from_env()
    config.validate()
    depth = config.max_hierarchy_depth if max_hierarchy_depth is None else max_hierarchy_depth
    plan = (
        classify_query_traversal(query, depth)
        if config.adaptive_traversal
        else fixed_query_traversal(depth)
    )
    record_cache = get_bridge_record_cache(db, table_name)
    pair_to_node, all_nodes = _forest_node_maps(forest, subfolder_path)
    allowed_node_ids = None
    if source_files is not None:
        source_files = {normalize("NFC", name) for name in source_files}
        all_nodes = [node for node in all_nodes
                     if normalize("NFC", source_name(node.meta or {})) in source_files]
        pair_to_node = {node.get_pair_id(): node for node in all_nodes}
        allowed_node_ids = {id(node) for node in all_nodes}
    entities = (list(shared_context.recognized_entities) if shared_context is not None and shared_context.recognized_entities is not None
                else _recognize_entities(query, nlp))

    if lookup_pair_ids is None:
        from trag_tree import hash

        lookup_pair_ids = hash.cuckoo_lookup_pair_ids

    initial_nodes: list[object] = []
    seen_initial: set[int] = set()
    raw_pair_count = kept_pair_count = 0
    entity_pairs = []
    for entity in entities:
        raw_pair_ids = [int(value) for value in lookup_pair_ids(entity) if int(value) in pair_to_node]
        raw_pair_count += len(raw_pair_ids)
        entity_pairs.append((entity, raw_pair_ids))
    # Only encode contexts for entities with in-scope Cuckoo candidates, keeping
    # every recognized entity and the original lookup/filter ordering.
    fast_stats = {}
    if config.contextual_fingerprints and config.adaptive_traversal and config.semantic_min_keep == 0:
        from rag_base.bridge_query_fast import warm_fast_query_cache, select_exact_seeds
        _, full_nodes = _forest_node_maps(forest)
        packed = warm_fast_query_cache(forest, full_nodes, record_cache, embed_model, _node_embedding)
        initial_nodes, fast_stats = select_exact_seeds(query, query_embedding, query_embedding_normalized,
            entities, entity_pairs, packed, embed_model, config, shared_context=shared_context,
            routing=shared_routing, query_plan=plan, context_batch_size=context_batch_size)
        kept_pair_count = fast_stats.get("retained_entity_abstract_pairs")
    else:
        query_signatures = (_query_context_signatures(query, [entity for entity, pairs in entity_pairs if pairs], embed_model, config,
                            query_embedding=query_embedding, query_embedding_normalized=query_embedding_normalized)
                            if config.contextual_fingerprints else {})
        for entity, raw_pair_ids in entity_pairs:
            filtered_pair_ids = _semantic_filter_pair_ids(query, entity, raw_pair_ids, pair_to_node,
                record_cache, embed_model, config, query_signatures=query_signatures.get(entity))
            kept_pair_count += len(filtered_pair_ids)
            for pair_id in filtered_pair_ids:
                node = pair_to_node.get(pair_id)
                if node is not None and id(node) not in seen_initial:
                    seen_initial.add(id(node))
                    initial_nodes.append(node)

    used_fallback = not initial_nodes
    if used_fallback:
        initial_nodes = _fallback_abstract_nodes(
            query_embedding,
            all_nodes,
            record_cache,
            embed_model,
            config.fallback_abstract_k,
        )

    skipped_for_budget = 0
    if config.adaptive_traversal:
        if not fast_stats or used_fallback:
            seed_similarities = cosine_similarity_batch(query_embedding, [_node_embedding(n, record_cache, embed_model) for n in initial_nodes], cache=record_cache.cosine_vectors)
            ranked = sorted(zip(seed_similarities, initial_nodes), key=lambda item: (-(0.85 * item[0] + 0.15 * max((item[1].get_entity_score(e, default=0.0) for e in entities), default=0.0) - 0.02 * item[1].get_level()), item[1].get_pair_id()))
            initial_nodes = [node for _, node in ranked[:config.initial_abstract_k]]
        expanded_nodes, factual_nodes, actual_depth = _guided_expansion(
            initial_nodes, plan, query_embedding, record_cache, embed_model, config,
            allowed_node_ids=allowed_node_ids,
        )
        candidate_chunk_ids, skipped_for_budget = _bounded_fact_ids(factual_nodes, query_embedding, record_cache, embed_model, config.max_candidate_chunks)
        if not candidate_chunk_ids:
            used_fallback = True
            fallback = _fallback_abstract_nodes(query_embedding, all_nodes, record_cache, embed_model, config.fallback_abstract_k)
            candidate_chunk_ids, skipped_for_budget = _bounded_fact_ids(fallback, query_embedding, record_cache, embed_model, config.max_candidate_chunks)
            expanded_nodes = list({id(n): n for n in expanded_nodes + fallback}.values())
            factual_nodes = fallback
    else:
        expanded_nodes = expand_nodes_bounded(
            initial_nodes, up_depth=plan.up_depth, down_depth=plan.down_depth,
            allowed_node_ids=allowed_node_ids,
        )
        factual_nodes = expanded_nodes
        candidate_chunk_ids = {int(chunk_id) for node in expanded_nodes for chunk_id in node.get_chunk_ids()}
        actual_depth = {"up": None, "down": None}

    candidate_records = []
    candidate_vectors = []
    for chunk_id in candidate_chunk_ids:
        record = record_cache.chunks.get(chunk_id)
        if record is None or not _path_matches(record.get("subfolder_path", ""), subfolder_path):
            continue
        if source_files is not None and normalize("NFC", source_name(record)) not in source_files:
            continue
        vector = record.get("embedding") or []
        if not vector:
            content = record.get("content", record.get("title", ""))
            vector = _encode_one(embed_model, content)
        candidate_records.append(record)
        candidate_vectors.append(vector)
    similarities = cosine_similarity_batch(
        query_embedding, candidate_vectors, cache=record_cache.cosine_vectors
    )
    ranked_chunks = list(zip(similarities, candidate_records))
    ranked_chunks.sort(key=lambda item: item[0], reverse=True)
    chunks = []
    for similarity, record in ranked_chunks[:k]:
        result = dict(record)
        result["similarity"] = similarity
        chunks.append(result)

    global_abstracts, relational_abstracts = [], []
    if include_abstracts:
        global_abstracts, relational_abstracts = _rank_abstracts_for_prompt(
            query_embedding,
            expanded_nodes,
            record_cache,
            embed_model,
            config.max_prompt_abstracts_per_layer,
        )
    import hashlib
    import json
    context_hash = hashlib.sha256(json.dumps({"chunks": [(r.get("chunk_id"), r.get("content", "")) for r in chunks],
        "global": global_abstracts, "relational": relational_abstracts}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    _QUERY_DIAGNOSTICS.set({
        "intent": plan.intent, "up_depth": plan.up_depth, "down_depth": plan.down_depth,
        "actual_up_depth": actual_depth["up"], "actual_down_depth": actual_depth["down"],
        "complexity": plan.complexity, "plan_reason": plan.reason,
        "entities": entities, "used_fallback": used_fallback,
        "candidate_chunk_count": len(ranked_chunks),
        "retrieved_chunk_count": len(chunks),
        "raw_entity_abstract_pairs": raw_pair_count, "retained_entity_abstract_pairs": kept_pair_count,
        "query_performance": fast_stats,
        "initial_abstract_ids": [node.get_pair_id() for node in initial_nodes],
        "visited_abstract_ids": [node.get_pair_id() for node in expanded_nodes],
        "factual_abstract_ids": [node.get_pair_id() for node in factual_nodes],
        "abstracts_skipped_for_candidate_budget": skipped_for_budget,
        "fingerprint_policy": "entity-local-window-v1" if config.contextual_fingerprints else "legacy-whole-abstract",
        "retrieval_context_hash": context_hash,
        "retrieved_sources": [{"chunk_id": record.get("chunk_id"), "abstract_id": record.get("bridge_leaf_id"),
                               "source_id": _source_fields(record)[0], "source_file": _source_fields(record)[1],
                               "similarity": record["similarity"]} for record in chunks],
    })
    if debug:
        print(
            "Bridge retrieval: "
            f"entities={entities}, intent={plan.intent}, "
            f"depth=({plan.up_depth},{plan.down_depth}), "
            f"fallback={used_fallback}, candidates={len(candidate_chunk_ids)}"
        )
    return BridgeRetrievalResult(
        chunks=chunks,
        global_abstracts=global_abstracts,
        relational_abstracts=relational_abstracts,
        entities=entities,
        plan=plan,
        used_fallback=used_fallback,
        candidate_chunk_count=len(candidate_chunk_ids),
    )


def build_layered_bridge_prompt(
    query: str,
    chunks: Sequence[Mapping],
    global_abstracts: Sequence[str],
    relational_abstracts: Sequence[str],
) -> str:
    """Organize context as global background, relations, then factual evidence."""

    global_text = "\n---\n".join(global_abstracts) or "(none)"
    relation_text = "\n---\n".join(relational_abstracts) or "(none)"
    evidence = []
    for chunk in chunks:
        source_id, filename = _source_fields(chunk)
        chunk_id = chunk.get("chunk_id", "unspecified")
        leaf_id = chunk.get("bridge_leaf_id", "unspecified")
        evidence.append(f"[Chunk ID: C{chunk_id} | Abstract ID: A{leaf_id} | source ID: {source_id} | file: {filename}]\n" + str(chunk.get("content", chunk.get("title", ""))))
    evidence_text = "\n---\n".join(evidence) or "(none)"
    import os
    answer_contract = ""
    if os.getenv("BRIDGE_ANSWER_FORMAT") == "short-reference-v1":
        answer_contract = ("Return exactly one line: **Answer:** followed by the concise final answer. "
                           "For multiple-choice questions, give the selected option text. "
                           "Include only what the question asks; omit explanations, option letters and source IDs.\n\n")
    return (
        "Answer the question in the same language as the question. Use the evidence "
        "as the factual authority; use summaries only to understand scope and relations. "
        "If the evidence is insufficient, say so briefly.\n\n"
        f"{answer_contract}"
        f"[Global Background]\n{global_text}\n\n"
        f"[Logical Relations and Local Abstracts]\n{relation_text}\n\n"
        f"[Factual Evidence]\n{evidence_text}\n\n"
        f"[Question]\n{query}"
    )

