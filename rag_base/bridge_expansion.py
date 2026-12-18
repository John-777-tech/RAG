"""One on-demand retrieval round for weak semantic evidence."""

from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True)
class ExpansionConfig:
    semantic_floor: float = 0.32
    corroboration_floor: float = 0.22
    duplicate_similarity: float = 0.90
    max_facets: int = 2
    neighbors_per_facet: int = 64
    new_per_facet: int = 16
    anchor_weight: float = 0.20
    min_support_gain: float = 0.02


def semantic_evidence(candidates, selected, config):
    """Return each facet's strongest passage and strongest non-duplicate companion."""
    support = candidates.semantic[selected]
    vectors = candidates.vectors[selected]
    top = np.argmax(support, axis=0)
    best = support[top, np.arange(support.shape[1])]
    similarity_to_top = np.einsum("ij,kj->ik", vectors, vectors[top])
    companion = np.where(similarity_to_top < config.duplicate_similarity, support, 0).max(axis=0)
    return top, best, companion


def weak_facets(best, companion, config):
    weak = np.flatnonzero((best < config.semantic_floor) & (companion < config.corroboration_floor))
    return weak[np.argsort(best[weak], kind="stable")][:config.max_facets]


def expand_once(bridge, enc, scope, source_files, first, initial, config=ExpansionConfig()):
    """Keep the first context and append independently supporting passages if they fit."""
    selected, context, tokens = initial
    top, best, companion = semantic_evidence(first, selected, config)
    weak = weak_facets(best, companion, config)
    meta = {"triggered": bool(weak.size), "weak_facets": weak.tolist(), "added_candidates": [],
            "accepted": False, "weak_support_gain": 0.0, "supplemented_facets": []}
    if not weak.size:
        return first, initial, meta

    ids = set(first.ids)
    added = set()
    for facet in weak:
        anchor = first.vectors[selected[top[facet]]]
        vector = (1 - config.anchor_weight) * enc[2][facet] + config.anchor_weight * anchor
        norm = np.linalg.norm(vector)
        vector = vector / norm if norm else enc[2][facet]
        ranked = bridge.corpus.dense_ids(vector, scope,
                                         config.neighbors_per_facet, source_files=source_files)
        added.update([cid for cid, _ in ranked if cid not in ids][:config.new_per_facet])
    meta["added_candidates"] = sorted(added)
    if not added:
        return first, initial, meta

    expanded = bridge.score_candidate_ids(enc, ids | added, first.bridge_ids,
                                          first.bridge_fallback, weights=first.weights)
    positions = {cid: i for i, cid in enumerate(expanded.ids)}
    selected_expanded = [positions[first.ids[i]] for i in selected]
    added_positions = [positions[cid] for cid in sorted(added)]
    for facet in weak:
        _, _, current_companions = semantic_evidence(expanded, selected_expanded, config)
        support = expanded.semantic[added_positions, facet]
        similarity = np.einsum("ij,kj->ik", expanded.vectors[added_positions], expanded.vectors[selected_expanded]).max(axis=1)
        gain = (support - current_companions[facet]) / 2
        order = np.lexsort((-expanded.relevance[added_positions], -gain))
        for k in order:
            if gain[k] < config.min_support_gain:
                break
            pos = added_positions[k]
            if pos in selected_expanded or similarity[k] >= config.duplicate_similarity or support[k] < config.corroboration_floor:
                continue
            trial = context + "\n\n---\n\n" + expanded.blocks[pos]
            cost = len(bridge.encoding.encode(trial, disallowed_special=()))
            if cost <= bridge.config.max_context_tokens:
                context, tokens = trial, cost
                selected_expanded.append(pos)
                meta["supplemented_facets"].append(int(facet))
                break
    if meta["supplemented_facets"]:
        _, final_best, final_companion = semantic_evidence(expanded, selected_expanded, config)
        meta["weak_support_gain"] = float(np.mean((final_best + final_companion - best - companion)[weak]) / 2)
        meta["accepted"] = True
        return expanded, (selected_expanded, context, tokens), meta
    return first, initial, meta
