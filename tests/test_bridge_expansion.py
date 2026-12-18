from types import SimpleNamespace

import numpy as np
import tiktoken

from rag_base.bridge_coverage import CoverageCandidates, CoverageConfig
from rag_base.bridge_expansion import ExpansionConfig, expand_once, semantic_evidence, weak_facets


def test_weak_facet_uses_semantic_support_and_checks_for_duplicate_passages():
    support = np.array([[0.25, 0.25, 0.37], [0.24, 0.18, 0.15], [0.10, 0.24, 0.16]])
    vectors = np.array([[1, 0], [1, 0], [0, 1]])
    pool = SimpleNamespace(semantic=support, vectors=vectors)

    config = ExpansionConfig()
    _, best, companion = semantic_evidence(pool, [0, 1, 2], config)
    assert weak_facets(best, companion, config).tolist() == [0]


def candidates(scores):
    n = len(scores)
    semantic = np.asarray(scores, dtype=np.float32).reshape(n, 1)
    return CoverageCandidates(list(range(n)), [f"C{i}\nDifferent source {i}." for i in range(n)],
                              np.eye(n), semantic[:, 0].copy(), semantic, semantic,
                              [set() for _ in range(n)], [set()], {}, set(), False)


def test_expansion_only_searches_when_weak_and_preserves_the_source_scope():
    encoding = tiktoken.get_encoding("cl100k_base")
    strong = candidates([0.50])
    weak = candidates([0.20])
    merged = candidates([0.20, 0.60])
    calls = []

    def dense(vector, scope, k, *, source_files):
        calls.append((scope, source_files))
        return [(0, 0.8), (1, 0.7)]

    def score(enc, ids, bridge_ids, bridge_fallback, *, weights):
        assert ids == {0, 1} and weights is weak.weights
        return merged

    bridge = SimpleNamespace(corpus=SimpleNamespace(dense_ids=dense), score_candidate_ids=score,
                             config=CoverageConfig(), encoding=encoding)
    enc = np.array([1.0]), ["example"], np.array([[1.0]])
    initial = ([0], "the original context", 5)
    paths = frozenset({"allowed.txt"})

    pool, selection, details = expand_once(bridge, enc, "scope", paths, strong, initial)
    assert pool is strong and selection == initial and not details["triggered"] and not calls

    pool, selection, details = expand_once(bridge, enc, "scope", paths, weak, initial)
    assert calls == [("scope", paths)] and details["accepted"]
    assert pool is merged and selection[0] == [0, 1] and details["added_candidates"] == [1]
    assert selection[1].startswith(initial[1])
