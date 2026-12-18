"""Use the immediate summary parent of each candidate to rerank original chunks."""

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np

from rag_base.bridge_coverage import terms
from rag_base.bridge_evidence_groups import CoherentBridge


class ParentNavigationBridge(CoherentBridge):
    """V7's pool, grouping and rendering, with an extra parent relevance signal."""

    def __init__(self, corpus, engine, encoding, config):
        super().__init__(corpus, engine, encoding, config)
        directory = corpus.v4_work
        groups = json.loads((directory / "groups.json").read_text())
        summaries = json.loads((directory / "leaf_summaries.json").read_text())
        progress = json.loads((directory / "leaf_vector_progress.json").read_text())
        self.vectors = np.load(directory / "leaf_vectors.npy", mmap_mode="r")
        if (progress["next"] != len(groups) or len(groups) != len(summaries)
                or self.vectors.shape != (len(groups), corpus.vectors.shape[1])
                or sha256(json.dumps(summaries, ensure_ascii=False).encode()).hexdigest() != progress["summary_hash"]):
            raise ValueError("Summary vectors do not match finished parent index")
        if not np.allclose(np.einsum("ij,ij->i", self.vectors, self.vectors), 1, atol=1e-3):
            raise ValueError("Invalid summary vector norms")
        self.parent = np.full(len(corpus.chunks), -1, dtype=np.int32)
        for parent_id, group in enumerate(groups):
            if not group or min(group) < 0 or max(group) >= len(self.parent) or len(set(group)) != len(group):
                raise ValueError("Invalid child IDs")
            if len({corpus.metadata[i]["source_file"] for i in group}) != 1 or (self.parent[group] >= 0).any():
                raise ValueError("Ambiguous or cross-file summary parent")
            self.parent[group] = parent_id
        if (self.parent < 0).any():
            raise ValueError("Chunk missing its summary parent")
        self.words = [terms(s) for s in summaries]

    def rank_with_parents(self, enc, pool):
        parents, child_positions = np.unique(self.parent[pool.ids], return_inverse=True)
        supporting = self.vectors[parents]
        whole = np.einsum("ij,j->i", supporting, enc[0])
        aspects = np.einsum("ij,kj->ik", supporting, enc[2]).max(axis=1)
        weights = pool.weights
        denominator = sum(weights.values())
        lexical = np.asarray([
            sum(weights[w] for w in sorted(self.words[p].intersection(weights))) / denominator
            if denominator else 0.0 for p in parents
        ])
        # Score only parents of in-pool children; subtracting the median gives
        # siblings an identical adjustment and leaves within-parent order intact.
        support = 0.50 * whole + 0.25 * aspects + 0.25 * lexical
        adjustment = 0.60 * (support - np.median(support))
        return replace(pool, relevance=pool.relevance + adjustment[child_positions])

    def select_context(self, query, encoded, pool, *, examples=False):
        return super().select_context(query, encoded, self.rank_with_parents(encoded, pool), examples=examples)
