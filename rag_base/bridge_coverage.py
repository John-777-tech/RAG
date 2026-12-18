"""Shared multi-aspect retrieval and token-budgeted evidence selection."""

from dataclasses import dataclass
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from rag_base.query_encoding import encode_retrieval_query


@dataclass(frozen=True)
class CoverageConfig:
    max_context_tokens: int = 2800
    max_passages: int = 12
    bridge_k: int = 32
    dense_k: int = 32
    facet_k: int = 8
    max_facets: int = 6
    lexical_weight: float = 0.30
    bridge_weight: float = 0.10
    coverage_weight: float = 0.90
    redundancy_weight: float = 0.20
    semantic_floor: float = 0.25
    token_cost_power: float = 0.35


BOUNDARY = re.compile(r"\n+|(?<=[?!;])\s+|(?<=\.)\s+(?=[A-Z])|\s+(?:versus|whereas)\s+", re.I)
CAMEL_CASE = re.compile(r"([a-z0-9])([A-Z])")
WORD = re.compile(r"[^\W_]+")
HEADING = "[Retrieved Evidence]\n"


def terms(text):
    words = WORD.findall(CAMEL_CASE.sub(r"\1 \2", text).casefold())
    return set(words) - ENGLISH_STOP_WORDS


def query_facets(query, limit):
    clauses = []
    for text in BOUNDARY.split(query.strip()):
        text = text.strip()
        if len(terms(text)) >= 2:
            clauses.append(text)
    clauses = list(dict.fromkeys(clauses)) or [query]
    if len(clauses) > limit:
        positions = np.linspace(0, len(clauses) - 1, limit).round().astype(int)
        clauses = [clauses[i] for i in positions]
    return clauses


def select_passages(blocks, vectors, relevance, support, encoding, config, *, adaptive=None):
    """Greedily maximize new facet support under the serialized evidence budget."""
    token_cost = np.asarray([max(1, len(encoding.encode(block, disallowed_special=()))) for block in blocks])
    covered = np.zeros(support.shape[1], dtype=np.float32)
    redundancy = np.zeros(len(blocks), dtype=np.float32)
    available = np.ones(len(blocks), dtype=bool)
    selected = []
    selected_text = set()
    context = HEADING.rstrip()
    tokens = len(encoding.encode(context))
    while available.any() and (adaptive is not None or len(selected) < config.max_passages):
        gain = np.maximum(support - covered, 0).mean(axis=1)
        if adaptive is not None:
            gain = adaptive.marginal(selected)
            if selected:
                available &= gain >= adaptive.min_gain
                if not available.any():
                    break
        utility = (relevance + config.coverage_weight * gain - config.redundancy_weight * redundancy)
        utility /= token_cost ** config.token_cost_power
        i = int(np.argmax(np.where(available, utility, -np.inf)))
        available[i] = False
        body = blocks[i].split("\n", 1)[-1].strip()
        if body in selected_text or (selected and utility[i] <= 0):
            continue
        candidate = f"{context}\n\n---\n\n{blocks[i]}" if selected else HEADING + blocks[i]
        cost = len(encoding.encode(candidate, disallowed_special=()))
        if cost > config.max_context_tokens:
            continue
        tokens, context = cost, candidate
        selected.append(i)
        selected_text.add(body)
        covered = np.maximum(covered, support[i])
        redundancy = np.maximum(redundancy, np.einsum("ij,j->i", vectors, vectors[i]))
    if not selected:
        i = int(np.argmax(relevance))
        encoded = encoding.encode(HEADING + blocks[i], disallowed_special=())
        context = encoding.decode(encoded[:config.max_context_tokens], errors="ignore")
        tokens = len(encoding.encode(context, disallowed_special=()))
        selected.append(i)
    return selected, context, tokens


@dataclass(frozen=True)
class AdaptiveCoverage:
    """Track best semantic support and the union of matched query terms."""

    semantic: np.ndarray
    term_matches: np.ndarray
    term_weights: np.ndarray
    lexical_weight: float
    min_gain: float

    def marginal(self, selected):
        if selected:
            best = self.semantic[selected].max(axis=0)
            matched = self.term_matches[selected].any(axis=0)
        else:
            best = np.zeros(self.semantic.shape[1], dtype=np.float32)
            matched = np.zeros(len(self.term_weights), dtype=bool)
        semantic_gain = np.maximum(self.semantic - best, 0).mean(axis=1)
        lexical_gain = np.einsum("ij,j->i", self.term_matches, self.term_weights * ~matched)
        return (1 - self.lexical_weight) * semantic_gain + self.lexical_weight * lexical_gain


@dataclass(frozen=True)
class CoverageCandidates:
    ids: list
    blocks: list
    vectors: np.ndarray
    relevance: np.ndarray
    support: np.ndarray
    semantic: np.ndarray
    documents: list
    facet_terms: list
    weights: dict
    bridge_ids: set
    bridge_fallback: bool

    def adaptive(self, lexical_weight, min_gain):
        keys = sorted(self.weights)
        normalized = dict.fromkeys(keys, 0.0)
        for facet in self.facet_terms:
            total = sum(self.weights[key] for key in sorted(facet))
            for key in facet:
                normalized[key] += self.weights[key] / total / len(self.facet_terms)
        matches = np.asarray([[key in doc for key in keys] for doc in self.documents], dtype=bool)
        weights = np.asarray([normalized[key] for key in keys], dtype=np.float32)
        return AdaptiveCoverage(self.semantic, matches, weights, lexical_weight, min_gain)


class CoverageBridge:
    """Combine Bridge paths and dense candidates using identical scoring across corpora."""

    def __init__(self, corpus, engine, encoding, config=CoverageConfig()):
        self.corpus = corpus
        self.engine = engine
        self.encoding = encoding
        self.config = config

    def encode(self, query):
        config = self.config
        model = self.engine.model
        whole = encode_retrieval_query(model, query)
        facets = query_facets(query, config.max_facets)
        splits = [whole if facet == query else encode_retrieval_query(model, facet) for facet in facets]
        return whole, facets, np.asarray(splits)

    def retrieve(self, query, enc, scope, source_files=None):
        candidates = self.score_candidates(query, enc, scope, source_files)
        selected, context, tokens = select_passages(
            candidates.blocks, candidates.vectors, candidates.relevance, candidates.support,
            self.encoding, self.config,
        )
        return context, tokens, [candidates.ids[i] for i in selected], {
            "facets": len(candidates.facet_terms), "candidate_count": len(candidates.ids),
            "bridge_candidate_count": len(candidates.bridge_ids),
            "selected_from_bridge": sum(candidates.ids[i] in candidates.bridge_ids for i in selected),
            "selected_count": len(selected), "bridge_fallback": candidates.bridge_fallback,
        }

    def score_candidates(self, query, enc, scope, source_files=None):
        whole, facets, split_vectors = enc
        config = self.config
        dense = self.corpus.dense_ids
        sources = dense(whole, scope, config.dense_k, source_files=source_files)
        ids = {cid for cid, _ in sources}
        for facet, vector in zip(facets, split_vectors, strict=True):
            if facet != query:
                ids.update(cid for cid, _ in dense(vector, scope, config.facet_k, source_files=source_files))
        routed = self.engine.retrieve(
            query, whole, scope, source_files=source_files, k=config.bridge_k, include_abstracts=False,
        )
        bridge_ids = {int(source["chunk_id"]) for source in routed.sources}
        return self.score_candidate_ids(enc, ids | bridge_ids, bridge_ids, routed.diagnostics["used_fallback"])

    def score_candidate_ids(self, enc, ids, bridge_ids, bridge_fallback, *, weights=None):
        whole, facets, split_vectors = enc
        config = self.config
        ids = sorted(ids)
        if not ids:
            raise RuntimeError("Bridge and dense retrieval found no allowed passages")
        vectors = np.asarray(self.corpus.vectors[ids])
        chunks = [self.corpus.chunks[cid] for cid in ids]
        documents = [terms(chunk) for chunk in chunks]
        where = [terms(facet) for facet in facets]
        if weights is None:
            counts = {key: sum(key in doc for doc in documents) for key in set().union(*where)}
            weights = {key: 1 + np.log((1 + len(ids)) / (1 + found)) for key, found in counts.items()}
        exact = np.zeros((len(ids), len(facets)), dtype=np.float32)
        for j, facet_terms in enumerate(where):
            total = sum(weights[key] for key in sorted(facet_terms))
            if total:
                for i, doc in enumerate(documents):
                    exact[i, j] = sum(weights[key] for key in sorted(doc & facet_terms)) / total
        facet_similarity = np.einsum("ij,kj->ik", vectors, split_vectors)
        whole_similarity = np.einsum("ij,j->i", vectors, whole)
        if not np.isfinite(facet_similarity).all() or not np.isfinite(whole_similarity).all():
            raise RuntimeError("Non-finite similarity in Bridge coverage retrieval")
        semantic = np.clip((facet_similarity - config.semantic_floor) / (1 - config.semantic_floor), 0, 1)
        support = (1 - config.lexical_weight) * semantic + config.lexical_weight * exact
        global_match = np.maximum(0, whole_similarity)
        relevance = (1 - config.lexical_weight) * global_match + config.lexical_weight * exact.max(axis=1)
        relevance += config.bridge_weight * np.array([cid in bridge_ids for cid in ids])
        blocks = [f"[Chunk C{cid} | {self.corpus.metadata[cid]['source_id']}]\n{chunk}"
                  for cid, chunk in zip(ids, chunks, strict=True)]
        return CoverageCandidates(ids, blocks, vectors, relevance, support, semantic, documents,
                                  where, weights, bridge_ids, bridge_fallback)
