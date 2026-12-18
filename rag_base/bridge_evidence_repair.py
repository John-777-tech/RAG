"""Protect per-facet evidence and repair deficits inside a frozen candidate pool."""

from dataclasses import dataclass

import numpy as np

from rag_base.bridge_coverage import HEADING


@dataclass(frozen=True)
class EvidenceRepairConfig:
    facet_fraction: float = 0.90
    relevance_fraction: float = 0.95


def repair_evidence(candidates, initial, encoding, budget, config=EvidenceRepairConfig(), *,
                    minimum_support=0.0, minimum_improvement=0.0):
    """Fill achievable evidence gaps while keeping all previously protected facets."""
    selected, context, tokens = initial
    selected = list(selected)
    scores = np.column_stack((candidates.support, candidates.relevance))
    blocks = candidates.blocks
    costs = np.asarray([len(encoding.encode(HEADING + block, disallowed_special=())) for block in blocks])
    viable = costs <= budget
    best = scores[viable].max(axis=0) if viable.any() else np.zeros(scores.shape[1])
    target = best * np.array([config.facet_fraction] * (scores.shape[1] - 1) + [config.relevance_fraction])
    active = (target > 0) & (best >= minimum_support)
    if not active.any():
        return initial, {"added": 0, "replaced": 0, "unmet_before": 0, "unmet_after": 0}
    quality = np.minimum(scores[:, active] / target[active], 1.0)
    coverage = quality[selected].max(axis=0)
    initial_gaps = int(np.count_nonzero(coverage < 1))
    counts = {"added": 0, "replaced": 0}
    bodies = [block.split("\n", 1)[-1].strip() for block in blocks]
    separator = "\n\n---\n\n"

    while np.any(coverage < 1):
        gains = np.maximum(quality - coverage, 0)
        if minimum_improvement:
            direct = scores[:, active]
            improvement = direct - (coverage * target[active])
            gains[(direct < minimum_support) | (improvement < minimum_improvement)] = 0
        gain = gains.sum(axis=1)
        eligible = viable & (gain > 1e-8)
        order = np.lexsort((-candidates.relevance, -gain / np.maximum(costs, 1) ** 0.35))
        selected_bodies = {bodies[i] for i in selected}
        exchange_order = sorted(range(len(selected)), key=lambda j: -costs[selected[j]])
        replacement = None
        for incoming in order[eligible[order]]:
            if bodies[incoming] in selected_bodies:
                continue
            trial = context + separator + blocks[incoming]
            size = len(encoding.encode(trial, disallowed_special=()))
            if size <= budget:
                replacement = selected + [incoming], trial, size, "added"
                break
            for position in exchange_order:
                exchanged = selected.copy()
                exchanged[position] = incoming
                updated = quality[exchanged].max(axis=0)
                if np.any(updated < coverage):
                    continue
                trial = HEADING + separator.join(blocks[i] for i in exchanged)
                size = len(encoding.encode(trial, disallowed_special=()))
                if size <= budget:
                    replacement = exchanged, trial, size, "replaced"
                    break
            if replacement is not None:
                break
        if replacement is None:
            break
        selected, context, tokens, action = replacement
        counts[action] += 1
        coverage = quality[selected].max(axis=0)
    return (selected, context, tokens), {**counts, "unmet_before": initial_gaps,
                                         "unmet_after": int(np.count_nonzero(coverage < 1))}
