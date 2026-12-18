"""Core, dependency-light enhancements for Bridge-RAG.

The functions in this module are deliberately independent from the vector DB and
LLM clients.  They are shared by offline index construction and online retrieval,
and can therefore be tested without downloading models or calling an API.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
import re
from typing import Iterable, Mapping, Sequence


BRIDGE_INDEX_VERSION = "bridge-rag-v4-entity-context"
BRIDGE_QUERY_VERSION = "adaptive-context-v4-fast1"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class BridgeConfig:
    """Runtime/index options with paper-compatible defaults and opt-in controls."""

    chunks_per_abstract: int = 5
    adaptive_window: bool = True
    min_window: int = 2
    max_window: int = 8
    window_similarity_threshold: float = 0.58
    hierarchy_branching_factor: int = 5
    max_hierarchy_depth: int = 3
    adaptive_traversal: bool = True
    semantic_signature_bits: int = 32
    semantic_hamming_threshold: float = 0.38
    semantic_min_keep: int = 0
    contextual_fingerprints: bool = True
    entity_priority_limit: int = 12
    context_max_chars: int = 320
    initial_abstract_k: int = 24
    expansion_beam: int = 12
    max_candidate_chunks: int = 2048
    traversal_similarity_floor: float = 0.18
    traversal_score_drop: float = 0.12
    entity_score_threshold: float = 0.18
    fallback_abstract_k: int = 5
    max_prompt_abstracts_per_layer: int = 8

    @classmethod
    def from_env(cls) -> "BridgeConfig":
        return cls(
            chunks_per_abstract=int(os.getenv("BRIDGE_CHUNKS_PER_ABSTRACT", "5")),
            adaptive_window=_env_bool("BRIDGE_ADAPTIVE_WINDOW", True),
            min_window=int(os.getenv("BRIDGE_MIN_WINDOW", "2")),
            max_window=int(os.getenv("BRIDGE_MAX_WINDOW", "8")),
            window_similarity_threshold=float(
                os.getenv("BRIDGE_WINDOW_SIMILARITY_THRESHOLD", "0.58")
            ),
            hierarchy_branching_factor=int(
                os.getenv("BRIDGE_HIERARCHY_BRANCHING_FACTOR", "5")
            ),
            max_hierarchy_depth=int(os.getenv("BRIDGE_MAX_DEPTH", "3")),
            adaptive_traversal=_env_bool("BRIDGE_ADAPTIVE_TRAVERSAL", True),
            semantic_signature_bits=int(
                os.getenv("BRIDGE_SEMANTIC_SIGNATURE_BITS", "32")
            ),
            semantic_hamming_threshold=float(
                os.getenv("BRIDGE_SEMANTIC_HAMMING_THRESHOLD", "0.38")
            ),
            semantic_min_keep=int(os.getenv("BRIDGE_SEMANTIC_MIN_KEEP", "0")),
            contextual_fingerprints=_env_bool("BRIDGE_CONTEXTUAL_FINGERPRINTS", True),
            entity_priority_limit=int(os.getenv("BRIDGE_ENTITY_PRIORITY_LIMIT", "12")),
            context_max_chars=int(os.getenv("BRIDGE_CONTEXT_MAX_CHARS", "320")),
            initial_abstract_k=int(os.getenv("BRIDGE_INITIAL_ABSTRACT_K", "24")),
            expansion_beam=int(os.getenv("BRIDGE_EXPANSION_BEAM", "12")),
            max_candidate_chunks=int(os.getenv("BRIDGE_MAX_CANDIDATE_CHUNKS", "2048")),
            traversal_similarity_floor=float(os.getenv("BRIDGE_TRAVERSAL_SIMILARITY_FLOOR", "0.18")),
            traversal_score_drop=float(os.getenv("BRIDGE_TRAVERSAL_SCORE_DROP", "0.12")),
            entity_score_threshold=float(
                os.getenv("BRIDGE_ENTITY_SCORE_THRESHOLD", "0.18")
            ),
            fallback_abstract_k=int(os.getenv("BRIDGE_FALLBACK_ABSTRACT_K", "5")),
            max_prompt_abstracts_per_layer=int(
                os.getenv("BRIDGE_MAX_PROMPT_ABSTRACTS_PER_LAYER", "8")
            ),
        )

    def validate(self) -> None:
        if self.chunks_per_abstract < 1:
            raise ValueError("chunks_per_abstract must be positive")
        if not 1 <= self.min_window <= self.max_window:
            raise ValueError("window sizes must satisfy 1 <= min_window <= max_window")
        if not 0.0 <= self.window_similarity_threshold <= 1.0:
            raise ValueError("window_similarity_threshold must be in [0, 1]")
        if self.hierarchy_branching_factor < 2:
            raise ValueError("hierarchy_branching_factor must be at least 2")
        if self.max_hierarchy_depth < 0:
            raise ValueError("max_hierarchy_depth cannot be negative")
        if min(self.entity_priority_limit, self.context_max_chars, self.initial_abstract_k, self.expansion_beam, self.max_candidate_chunks) < 1:
            raise ValueError("entity, context and retrieval budgets must be positive")
        if self.semantic_signature_bits not in {16, 32, 64}:
            raise ValueError("semantic_signature_bits must be 16, 32, or 64")
        if self.contextual_fingerprints and self.semantic_signature_bits not in {16, 32}:
            raise ValueError("Persistent entity-local fingerprints use 16 or 32 bits")
        if not 0.0 <= self.semantic_hamming_threshold <= 1.0:
            raise ValueError("semantic_hamming_threshold must be in [0, 1]")


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    # NumPy arrays deliberately reject implicit truth-value checks.  Use the
    # sequence length so this helper accepts both Python lists and model output.
    if len(left) != len(right) or len(left) == 0:
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(a) * float(a) for a in left))
    right_norm = math.sqrt(sum(float(b) * float(b) for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _cosine_vector_entry(vector, np, cache):
    key = id(vector)
    entry = cache.get(key) if cache is not None else None
    if entry is not None and entry[0] is vector:
        return entry
    array = np.asarray(vector, dtype=np.float64)
    norm = math.sqrt(float(np.cumsum(array * array)[-1])) if len(array) else 0.0
    # Keep the source alive so object IDs cannot be reused for a different vector.
    entry = (vector, array, norm)
    if cache is not None:
        cache[key] = entry
    return entry


def warm_cosine_vectors(vectors: Iterable[Sequence[float]], cache: dict) -> None:
    try:
        import numpy as np
    except ImportError:
        return
    for vector in vectors:
        _cosine_vector_entry(vector, np, cache)


def cosine_similarity_batch(
    left: Sequence[float], rights: Sequence[Sequence[float]], *, cache=None, batch_size=256
) -> list[float]:
    """Score bounded batches using the scalar algorithm's addition order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(left) == 0:
        return [0.0] * len(rights)
    try:
        import numpy as np
    except ImportError:
        return [cosine_similarity(left, right) for right in rights]
    query = np.asarray(left, dtype=np.float64)
    query_norm = math.sqrt(float(np.cumsum(query * query)[-1]))
    scores = [0.0] * len(rights)
    if query_norm == 0.0:
        return scores
    for start in range(0, len(rights), batch_size):
        batch = rights[start:start + batch_size]
        valid = [i for i, vector in enumerate(batch) if len(vector) == len(left)]
        if not valid:
            continue
        entries = [_cosine_vector_entry(batch[i], np, cache) for i in valid]
        matrix = np.stack([entry[1] for entry in entries])
        products = matrix * query
        np.cumsum(products, axis=1, out=products)
        for row, i in enumerate(valid):
            norm = entries[row][2]
            if norm != 0.0:
                scores[start + i] = float(products[row, -1]) / (query_norm * norm)
    return scores


def _mean_vector(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    width = len(vectors[0])
    if width == 0 or any(len(vector) != width for vector in vectors):
        return []
    return [sum(float(vector[i]) for vector in vectors) / len(vectors) for i in range(width)]


def adaptive_chunk_groups(
    embeddings: Sequence[Sequence[float]],
    *,
    min_window: int = 2,
    max_window: int = 8,
    similarity_threshold: float = 0.58,
) -> list[list[int]]:
    """Group consecutive chunks without crossing a semantic boundary.

    A candidate chunk must remain similar both to its immediate predecessor and
    to the centroid of the current group.  The centroid check prevents semantic
    chain drift, where every adjacent pair is similar but the first and last
    chunks discuss different topics.
    """

    count = len(embeddings)
    if count == 0:
        return []
    if not 1 <= min_window <= max_window:
        raise ValueError("expected 1 <= min_window <= max_window")

    groups: list[list[int]] = []
    start = 0
    while start < count:
        group = [start]
        cursor = start + 1
        while cursor < count and len(group) < max_window:
            if len(group) < min_window:
                group.append(cursor)
                cursor += 1
                continue

            previous_similarity = cosine_similarity(
                embeddings[group[-1]], embeddings[cursor]
            )
            centroid = _mean_vector([embeddings[index] for index in group])
            centroid_similarity = cosine_similarity(centroid, embeddings[cursor])
            mean_similarity = (previous_similarity + centroid_similarity) / 2.0
            if mean_similarity < similarity_threshold:
                break
            group.append(cursor)
            cursor += 1

        groups.append(group)
        start = group[-1] + 1

    # Do not leave a tiny tail when it can be merged without violating max_window.
    if len(groups) >= 2 and len(groups[-1]) < min_window:
        tail = groups[-1]
        previous = groups[-2]
        if len(previous) + len(tail) <= max_window:
            groups[-2] = previous + tail
            groups.pop()
    return groups


def fixed_chunk_groups(count: int, size: int = 5) -> list[list[int]]:
    """Paper-compatible deterministic grouping of consecutive chunks."""

    if size < 1:
        raise ValueError("size must be positive")
    return [list(range(start, min(start + size, count))) for start in range(0, count, size)]


_LATIN_TERM = re.compile(r"\b(?:[A-Z][A-Za-z0-9-]{2,}|[A-Z]{2,}|[a-z][a-z0-9-]{3,})\b")
_CJK_TERM = re.compile(r"[\u3400-\u9fff]{2,8}")
_STOP_TERMS = {
    "about", "after", "also", "because", "before", "between", "could",
    "from", "have", "into", "more", "other", "should", "that", "their",
    "these", "they", "this", "those", "using", "were", "which", "with",
    "一个", "一些", "以及", "使用", "可以", "因为", "如果", "对于", "我们", "这个",
}


def extract_priority_terms(texts: Sequence[str], limit: int = 12) -> list[str]:
    """Extract lightweight salient terms for the summary-preservation prompt."""

    joined = "\n".join(texts)
    if not joined:
        return []
    occurrences: dict[str, tuple[str, int, int]] = {}
    for pattern in (_LATIN_TERM, _CJK_TERM):
        for match in pattern.finditer(joined):
            original = match.group(0)
            normalized = original.casefold()
            if normalized in _STOP_TERMS:
                continue
            display, count, first = occurrences.get(normalized, (original, 0, match.start()))
            occurrences[normalized] = (display, count + 1, min(first, match.start()))

    text_length = max(len(joined), 1)
    ranked = sorted(
        occurrences.values(),
        key=lambda item: (
            math.log1p(item[1]) * (1.0 + 0.35 * (1.0 - item[2] / text_length)),
            len(item[0]),
        ),
        reverse=True,
    )
    return [display for display, _, _ in ranked[:limit]]


def compute_entity_abstract_scores(
    abstract_texts: Mapping[int, str],
    entities: Iterable[str],
    entity_pair_ids: Mapping[str, Iterable[int]] | None = None,
) -> dict[str, dict[int, float]]:
    """Compute bounded TF-IDF-position scores for entity/abstract links.

    Scores are in [0, 1].  Raw frequency is not used alone, so ubiquitous terms
    receive less weight than entities that are locally distinctive.
    """

    normalized_entities = sorted(
        {entity.strip().casefold() for entity in entities if entity and entity.strip()},
        key=len,
        reverse=True,
    )
    lowered = {pair_id: text.casefold() for pair_id, text in abstract_texts.items()}
    document_count = max(len(lowered), 1)
    maximum_idf = math.log((document_count + 1) / 1.0) + 1.0
    result: dict[str, dict[int, float]] = {}

    for entity in normalized_entities:
        matches: list[tuple[int, int, int, int]] = []
        if entity_pair_ids is None:
            candidate_items = lowered.items()
        else:
            candidate_items = (
                (pair_id, lowered[pair_id])
                for pair_id in set(entity_pair_ids.get(entity, ()))
                if pair_id in lowered
            )
        for pair_id, text in candidate_items:
            count = text.count(entity)
            if count:
                matches.append((pair_id, count, text.find(entity), max(len(text), 1)))
        if not matches:
            continue

        document_frequency = len(matches)
        idf = math.log((document_count + 1) / (document_frequency + 1)) + 1.0
        idf_score = min(1.0, idf / maximum_idf)
        per_abstract: dict[int, float] = {}
        for pair_id, count, first_position, text_length in matches:
            tf_score = 1.0 - math.exp(-count)
            position_score = 1.0 - min(first_position / text_length, 1.0)
            # Specificity is the dominant signal; otherwise a frequent generic
            # entity (for example, "virus") would outrank a rarer domain anchor.
            score = 0.30 * tf_score + 0.55 * idf_score + 0.15 * position_score
            per_abstract[pair_id] = round(min(max(score, 0.0), 1.0), 6)
        result[entity] = per_abstract
    return result


@lru_cache(maxsize=16)
def _lsh_projection_signs(width: int, bits: int, seed: int) -> tuple:
    """Generate each deterministic hyperplane once, independent of vectors."""
    mask = (1 << 64) - 1
    rows = []
    for bit in range(bits):
        state = (seed ^ ((bit + 1) * 0x9E3779B97F4A7C15)) & mask
        signs = []
        for _ in range(width):
            state ^= (state << 13) & mask
            state ^= state >> 7
            state ^= (state << 17) & mask
            signs.append(1 if state & 1 else -1)
        rows.append(tuple(signs))
    return tuple(rows)


@lru_cache(maxsize=16)
def _lsh_projection_matrix(width: int, bits: int, seed: int):
    import numpy as np
    matrix = np.asarray(_lsh_projection_signs(width, bits, seed), dtype=np.float64)
    matrix.setflags(write=False)
    return matrix


def embedding_to_lsh_signature(
    embedding: Sequence[float], bits: int = 32, seed: int = 0xB1D63
) -> int:
    """Preserve the original sequential sums while avoiding repeated RNG work."""
    if bits not in {16, 32, 64}:
        raise ValueError("bits must be 16, 32, or 64")
    if len(embedding) == 0:
        return 0
    try:
        import numpy as np
    except ImportError:
        projections = []
        for signs in _lsh_projection_signs(len(embedding), bits, seed):
            projection = 0.0
            for value, sign in zip(embedding, signs):
                projection += float(value) if sign == 1 else -float(value)
            projections.append(projection)
    else:
        products = _lsh_projection_matrix(len(embedding), bits, seed) * np.asarray(embedding, dtype=np.float64)
        # cumsum preserves left-to-right addition. A BLAS dot product could
        # change cancellation and therefore a signature bit near zero.
        np.cumsum(products, axis=1, out=products)
        projections = products[:, -1]
    signature = 0
    for bit, projection in enumerate(projections):
        if projection >= 0.0:
            signature |= 1 << bit
    return signature


def normalized_hamming_distance(left: int, right: int, bits: int = 32) -> float:
    if bits not in {16, 32, 64}:
        raise ValueError("bits must be 16, 32, or 64")
    mask = (1 << bits) - 1
    return ((left ^ right) & mask).bit_count() / bits


@dataclass(frozen=True)
class QueryTraversalPlan:
    intent: str
    up_depth: int
    down_depth: int
    complexity: str = "unspecified"
    reason: str = ""


def classify_query_traversal(query: str, max_depth: int = 3) -> QueryTraversalPlan:
    """Classify a query into global, detail, or mixed tree traversal."""

    normalized = query.casefold()
    global_markers = (
        "summar", "overview", "background", "overall", "main idea", "theme",
        "概述", "总结", "综述", "背景", "整体", "全局", "主要内容",
    )
    detail_markers = (
        "what is", "who", "when", "where", "which", "how many", "parameter",
        "definition", "具体", "参数", "数值", "多少", "何时", "哪里", "是什么",
        "如何", "步骤",
    )
    mixed_markers = (
        "compare", "relationship", "difference", "cause", "effect", "why",
        "multi-hop", "综合", "比较", "关系", "区别", "原因", "影响", "为什么",
    )
    depth = max(0, max_depth)
    words = len(re.findall(r"\w+", normalized))
    explicit_multi = any(marker in normalized for marker in ("multi-hop", "multiple documents", "combine information", "多跳", "跨文档"))
    if any(marker in normalized for marker in mixed_markers):
        budget = depth if explicit_multi or words >= 60 else min(depth, 2)
        return QueryTraversalPlan("mixed", budget, budget, "multi-hop" if budget >= 3 else "relational", "relational query budget")
    if any(marker in normalized for marker in global_markers):
        return QueryTraversalPlan("global", depth, 0, "global", "higher-level background requested")
    if explicit_multi:
        return QueryTraversalPlan("mixed", depth, depth, "multi-hop", "explicit multi-hop request")
    if any(marker in normalized for marker in detail_markers):
        clinical = any(marker in normalized for marker in ("presents", "history", "symptoms", "diagnosis", "physical examination"))
        exact = re.search(r"\b(?:how many|when (?:did|was)|who (?:is|was)|what (?:is|was) the (?:date|name|number|value|percentage))\b", normalized)
        if exact and words <= 35 and not clinical:
            return QueryTraversalPlan("detail", 0, 0, "single-fact", "direct fact; initial abstract only")
        if clinical or words >= 90:
            return QueryTraversalPlan("detail", min(depth, 1), min(depth, 2), "multi-evidence", "case reasoning with bounded local evidence")
        return QueryTraversalPlan("detail", 0, min(depth, 1), "single-hop", "simple detail query")
    default_depth = min(depth, 1)
    return QueryTraversalPlan("balanced", default_depth, default_depth, "uncertain", "unclassified query; conservative expansion")


def fixed_query_traversal(max_depth: int) -> QueryTraversalPlan:
    """Equation (1) in the paper: expand both parents and children to depth d."""

    depth = max(0, max_depth)
    return QueryTraversalPlan("paper-fixed", depth, depth)


def expand_nodes_bounded(
    initial_nodes: Iterable[object], up_depth: int, down_depth: int, *, allowed_node_ids: set[int] | None = None
) -> list[object]:
    """Return unique nodes reached within independent upward/downward budgets."""

    ordered: list[object] = []
    seen: set[int] = set()

    def add(node: object) -> bool:
        identity = id(node)
        if identity in seen or (allowed_node_ids is not None and identity not in allowed_node_ids):
            return False
        seen.add(identity)
        ordered.append(node)
        return True

    starts = [node for node in initial_nodes if node is not None
              and (allowed_node_ids is None or id(node) in allowed_node_ids)]
    for node in starts:
        add(node)

    frontier = starts
    for _ in range(max(0, up_depth)):
        next_frontier = []
        for node in frontier:
            parent = node.get_parent()
            if parent is not None and add(parent):
                next_frontier.append(parent)
        frontier = next_frontier
        if not frontier:
            break

    frontier = starts
    for _ in range(max(0, down_depth)):
        next_frontier = []
        for node in frontier:
            for child in node.get_children():
                if add(child):
                    next_frontier.append(child)
        frontier = next_frontier
        if not frontier:
            break
    return ordered

