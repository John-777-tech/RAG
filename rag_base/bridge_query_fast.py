"""Exact best-first seed selection with lazy, query-local context encoding.

For min_keep=0 a node passes iff any of its entity/window gates passes. Seed
ranking is independent of those gates, so lower-ranked nodes need no further
gating once the first k possible nodes have passed. This changes evaluation
order, not the selected seeds. Other policies use the legacy retrieval path.
"""
from dataclasses import dataclass
import math
from threading import Lock

import numpy as np

from rag_base.bridge_enhancements import _cosine_vector_entry, embedding_to_lsh_signature
from rag_base.entity_context import local_contexts
from rag_base.context_encoder import prepare_context_encoder

_CACHE = {}
_LOCK = Lock()
_BYTE_POPCOUNTS = np.asarray([value.bit_count() for value in range(256)], dtype=np.uint8)


@dataclass
class PackedEntity:
    pair_ids: np.ndarray
    positions: np.ndarray
    rank_scores: np.ndarray
    gate_scores: np.ndarray
    signatures: np.ndarray
    valid: np.ndarray
    missing: np.ndarray


@dataclass
class PackedForest:
    forest: object
    model: object
    records: object
    nodes: tuple
    pair_positions: dict
    vectors: np.ndarray
    norms: np.ndarray
    levels: np.ndarray
    entities: dict
    context_encoder: object
    context_policy: object = None


def clear_fast_query_caches():
    with _LOCK:
        _CACHE.clear()


def warm_fast_query_cache(forest, nodes, records, model, node_embedding):
    key = (id(forest), id(records), id(model))
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        nodes = tuple(nodes)
        entries = [_cosine_vector_entry(node_embedding(node, records, model), np, records.cosine_vectors) for node in nodes]
        vectors = np.stack([entry[1] for entry in entries]) if entries else np.empty((0, 0))
        norms = np.asarray([entry[2] for entry in entries], dtype=np.float64)
        if not np.isfinite(vectors).all() or not np.isfinite(norms).all():
            raise ValueError("Non-finite abstract embedding in the query index")
        grouped = {}
        for position, node in enumerate(nodes):
            scores = getattr(node, "entity_scores", {})
            signatures = getattr(node, "entity_context_signatures", {})
            for entity in scores.keys() | signatures.keys():
                sigs = tuple(signatures.get(entity, ()))
                grouped.setdefault(entity, []).append((node.get_pair_id(), position,
                    node.get_entity_score(entity, default=0.), node.get_entity_score(entity, default=1.),
                    sigs, entity in scores and not sigs))
        entities = {}
        for entity, values in grouped.items():
            values.sort(key=lambda row: row[0])
            width = max(1, max(len(row[4]) for row in values))
            sigs = np.zeros((len(values), width), dtype=np.uint64)
            valid = np.zeros_like(sigs, dtype=bool)
            for i, row in enumerate(values):
                sigs[i, :len(row[4])] = row[4]
                valid[i, :len(row[4])] = True
            entities[entity] = PackedEntity(np.asarray([r[0] for r in values], dtype=np.int64),
                np.asarray([r[1] for r in values], dtype=np.int64), np.asarray([r[2] for r in values]),
                np.asarray([r[3] for r in values]), sigs, valid, np.asarray([r[5] for r in values]))
        policies = {getattr(node, "context_signature_policy", None) for node in nodes}
        if len(policies) > 1:
            raise RuntimeError("Mixed document fingerprint policies in one forest")
        policy = next(iter(policies), None)
        built = PackedForest(forest, model, records, nodes,
            {node.get_pair_id(): i for i, node in enumerate(nodes)}, vectors, norms,
            np.asarray([node.get_level() for node in nodes]), entities,
            None if policy else prepare_context_encoder(model), policy)
        _CACHE[key] = built
        return built


def _cosines(query, positions, packed):
    query = np.asarray(query, dtype=np.float64)
    result = np.zeros(len(positions), dtype=np.float64)
    if not len(query) or packed.vectors.shape[1] != len(query):
        return result
    norm = math.sqrt(float(np.cumsum(query * query)[-1]))
    if norm == 0.:
        return result
    for start in range(0, len(positions), 256):
        ids = positions[start:start + 256]
        products = packed.vectors[ids] * query
        np.cumsum(products, axis=1, out=products)
        denominator = norm * packed.norms[ids]
        np.divide(products[:, -1], denominator, out=result[start:start + len(ids)], where=denominator != 0.)
    return result


def _bit_counts(values):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    # Exact byte lookup replaces 64 array passes on NumPy <2. Counts are
    # independent of byte order, and the maximum possible total is 64.
    values = np.asarray(values, dtype=np.uint64)
    byte_values = np.frombuffer(np.ascontiguousarray(values).data, dtype=np.uint8)
    return _BYTE_POPCOUNTS[byte_values.reshape(values.shape + (8,))].sum(axis=-1, dtype=np.uint8)


def _rank_candidates(query, ids, positions, weights, packed):
    """Use native matrix scoring and refine potentially ambiguous orderings.

    Both dot products use float64. Their summation orders can differ. A
    conservative rounding envelope groups overlapping scores, which are then
    recomputed with the original sequential cumsum before final ordering.
    """
    query = np.asarray(query, dtype=np.float64)
    norms = packed.norms[positions]
    similarities = np.zeros(len(positions), dtype=np.float64)
    if len(query) and packed.vectors.shape[1] == len(query):
        qnorm = math.sqrt(float(np.cumsum(query * query)[-1]))
        if qnorm:
            # einsum avoids Accelerate BLAS's spurious FP-status warnings on
            # this ARM runtime while retaining native vectorized scoring.
            np.divide(np.einsum("ij,j->i", packed.vectors[positions], query, optimize=False), qnorm * norms,
                      out=similarities, where=norms != 0.)
    levels = packed.levels[positions]
    scores = .85 * similarities + .15 * weights[positions] - .02 * levels
    ids = np.asarray(ids, dtype=np.int64)
    order = np.lexsort((ids, -scores))
    # Cauchy-Schwarz bounds the absolute dot-product rounding error after
    # division by the same cached norms. Include score arithmetic as well.
    bound = 16 * max(1, len(query)) * np.finfo(np.float64).eps * max(1., float(np.max(np.abs(weights[positions]))), float(np.max(np.abs(levels))))
    close = np.flatnonzero(np.diff(-scores[order]) <= 2 * bound)
    refined = 0
    if len(close):
        groups = np.split(close, np.flatnonzero(np.diff(close) > 1) + 1)
        for group in groups:
            selected = order[group[0]:group[-1] + 2]
            exact = _cosines(query, positions[selected], packed)
            scores[selected] = .85 * exact + .15 * weights[positions[selected]] - .02 * levels[selected]
            refined += len(selected)
        order = np.lexsort((ids, -scores))
    return order, refined


def select_exact_seeds(query, query_embedding, query_embedding_normalized, entities,
                       entity_pairs, packed, model, config, *, shared_context=None, routing=None, query_plan=None,
                       context_batch_size=1):
    """Return the same gated top-k seeds without encoding irrelevant windows."""
    ids = sorted({pair for _, pairs in entity_pairs for pair in pairs})
    stats = {"policy": "exact-lazy-context-v1", "raw_unique_abstracts": len(ids),
             "available_context_texts": 0, "encoded_context_texts": 0, "evaluated_context_texts": 0,
             "query_vector_reused": False, "evaluated_entity_context_comparisons": 0,
             "retained_pairs_complete": False}
    if context_batch_size < 1 or not isinstance(context_batch_size, int):
        raise ValueError("context_batch_size must be a positive integer")
    stats["context_encoder_calls"] = 0
    if shared_context is not None and (packed.context_policy != shared_context.policy or shared_context.text != query):
        raise RuntimeError("Shared Query/document context policy or text mismatch")
    stats["context_encoder_backend"] = "shared-query-token-pool" if shared_context is not None else packed.context_encoder.backend
    stats["route"] = "refine" if shared_context is not None else "legacy-local-context"
    if not ids:
        stats.update(retained_pairs_complete=True, retained_entity_abstract_pairs=0)
        return [], stats
    positions = np.asarray([packed.pair_positions[pair] for pair in ids], dtype=np.int64)
    weights = np.zeros(len(packed.nodes), dtype=np.float64)
    for entity in entities:
        record = packed.entities.get(entity)
        if record is not None:
            weights[record.positions] = np.maximum(weights[record.positions], record.rank_scores)
    order, stats["ranking_refined_nodes"] = _rank_candidates(query_embedding, ids, positions, weights, packed)
    candidate_ids = np.asarray(ids, dtype=np.int64)
    if shared_context is not None and routing and routing["enabled"]:
        first = order[:max(2, min(config.initial_abstract_k, len(order)))]
        first_nodes = [packed.nodes[positions[i]] for i in first]
        cosines = _cosines(query_embedding, positions[first[:2]], packed)
        support = sum(first_nodes[0].get_entity_score(entity, default=0.) > 0 for entity in entities) / max(1, len(entities))
        coverage = len({chunk for node in first_nodes[:3] for chunk in node.get_chunk_ids()})
        confident = (query_plan is not None and query_plan.intent == "detail" and len(entities) <= routing["max_entities"]
            and (shared_context.total_tokens or len(shared_context.offsets)) <= routing["max_tokens"] and len(cosines) == 2
            and cosines[0] >= routing["min_similarity"] and cosines[0] - cosines[1] >= routing["min_margin"]
            and support >= routing["min_support_ratio"] and coverage >= 3)
        stats["route_confidence"] = {"top_similarity": float(cosines[0]),
            "margin": float(cosines[0] - cosines[1]) if len(cosines)>1 else 0., "entity_support": support, "chunk_coverage": coverage}
        if confident:
            stats.update(route="lightweight", retained_entity_abstract_pairs=None)
            return first_nodes[:config.initial_abstract_k], stats
    # IDs are sorted, so entity rows map to the candidate pool by searchsorted.
    windows = {}
    edge_groups = []
    for entity, pairs in entity_pairs:
        record = packed.entities.get(entity)
        if record is None or not pairs:
            continue
        contexts = local_contexts(query, entity, max_chars=config.context_max_chars)
        if not contexts:
            continue
        pairs = np.asarray(pairs, dtype=np.int64)
        offsets = np.searchsorted(record.pair_ids, pairs)
        valid = offsets < len(record.pair_ids)
        offsets = offsets[valid]
        pairs = pairs[valid]
        same = record.pair_ids[offsets] == pairs
        offsets, pairs = offsets[same], pairs[same]
        if np.any(record.missing[offsets]):
            bad = pairs[np.flatnonzero(record.missing[offsets])[0]]
            raise RuntimeError(f"Missing entity-local fingerprint: entity={entity!r}, abstract={bad}")
        has_signature = record.valid[offsets].any(axis=1)
        offsets, pairs = offsets[has_signature], pairs[has_signature]
        if not len(pairs):
            continue
        penalty = 0.10 * (1.0 - record.gate_scores[offsets])
        possible = penalty <= config.semantic_hamming_threshold
        offsets, pairs, penalty = offsets[possible], pairs[possible], penalty[possible]
        if not len(pairs):
            continue
        local_positions = np.searchsorted(candidate_ids, pairs)
        group = (local_positions, record.signatures[offsets], record.valid[offsets], penalty, np.zeros(len(pairs), dtype=bool))
        edge_groups.append(group)
        for window in contexts:
            key = (window["start"], window["end"]) if shared_context is not None else window["text"]
            windows.setdefault(key, []).append(group)
    stats["available_context_texts"] = len(windows)
    texts = list(windows)
    window_positions = [np.unique(np.concatenate([group[0] for group in windows[text]])) for text in texts]
    pending = np.zeros(len(ids), dtype=np.int64)
    for group_positions in window_positions:
        pending[group_positions] += 1
    passed = np.zeros(len(ids), dtype=bool)
    processed = np.zeros(len(texts), dtype=bool)
    prefetched_vectors = {}
    mask = np.uint64((1 << config.semantic_signature_bits) - 1)
    while True:
        possible = order[(passed | (pending > 0))[order]][:config.initial_abstract_k]
        uncertain = possible[~passed[possible]]
        if not len(uncertain):
            break
        needed = np.zeros(len(ids), dtype=bool)
        needed[uncertain] = True
        # Resolve the most higher-ranked undecided nodes with each encoding.
        coverage = [int(np.count_nonzero(needed[indexes])) if not processed[i] else -1
                    for i, indexes in enumerate(window_positions)]
        # A query-identical window is free only under the explicit same-model,
        # same-normalization contract at the caller.
        if shared_context is None and query_embedding_normalized and query in windows and not processed[texts.index(query)] and coverage[texts.index(query)] > 0:
            chosen = texts.index(query)
        else:
            chosen = max(range(len(texts)), key=lambda i: coverage[i])
        assert coverage[chosen] > 0
        text = texts[chosen]
        if shared_context is not None:
            signature = np.uint64(shared_context.signature(*text, bits=config.semantic_signature_bits))
        elif query_embedding_normalized and text == query:
            vector = query_embedding
            stats["query_vector_reused"] = True
        else:
            if text not in prefetched_vectors:
                # Batch only unresolved windows that can affect the current
                # top-k. Every gate still uses its original isolated-window
                # embedding; no confidence score can bypass a rejection.
                extra = sorted((i for i in range(len(texts)) if i != chosen
                    and coverage[i] > 0 and texts[i] not in prefetched_vectors
                    and not (query_embedding_normalized and texts[i] == query)),
                    key=lambda i: (-coverage[i], i))
                batch = [text] + [texts[i] for i in extra[:context_batch_size - 1]]
                vectors = packed.context_encoder.encode(batch)
                prefetched_vectors.update(zip(batch, vectors))
                stats["encoded_context_texts"] += len(batch)
                stats["context_encoder_calls"] += 1
            vector = prefetched_vectors[text]
        if shared_context is None:
            signature = np.uint64(embedding_to_lsh_signature(vector, bits=config.semantic_signature_bits))
        for node_positions, document_signatures, valid, penalty, passed_edges in windows[text]:
            counts = _bit_counts((document_signatures ^ signature) & mask)
            counts = np.where(valid, counts, config.semantic_signature_bits + 1)
            distances = counts.min(axis=1) / config.semantic_signature_bits + penalty
            accepted = distances <= config.semantic_hamming_threshold
            passed[node_positions[accepted]] = True
            passed_edges |= accepted
            stats["evaluated_entity_context_comparisons"] += int(valid.sum())
        pending[window_positions[chosen]] -= 1
        processed[chosen] = True
        stats["evaluated_context_texts"] += 1
    selected = order[passed[order]][:config.initial_abstract_k]
    stats["retained_pairs_complete"] = bool(np.all(processed))
    stats["retained_entity_abstract_pairs"] = sum(int(group[4].sum()) for group in edge_groups) if stats["retained_pairs_complete"] else None
    stats["context_encoder_backend"] = "shared-query-token-pool" if shared_context is not None else packed.context_encoder.backend
    # The complete retained edge count is deliberately unspecified when gates
    # were skipped. Never present a partial count as an exhaustive statistic.
    return [packed.nodes[positions[i]] for i in selected], stats
