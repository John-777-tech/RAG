from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from rag_base.bridge_parent_navigation import ParentNavigationBridge


@dataclass
class Pool:
    ids: list
    weights: dict
    relevance: np.ndarray


def test_parents_adjust_only_their_children_and_preserve_within_parent_margin():
    method = object.__new__(ParentNavigationBridge)
    method.vectors = np.eye(3)
    method.parent = np.array([0, 1, 1, 2])
    method.words = [{"growth"}, {"rate"}, {"not", "searched"}]
    pool = Pool([1, 0, 2], {"growth": 1}, np.array([0.5, 0.4, 0.3]))
    result = method.rank_with_parents((np.array([1, 0, 0]), None, np.array([[1, 0, 0]])), pool)
    assert result.ids == pool.ids and result.relevance.argmax() == 1
    np.testing.assert_allclose(result.relevance[0] - result.relevance[2], 0.2)
    np.testing.assert_allclose(pool.relevance, [0.5, 0.4, 0.3])


def test_single_parent_does_not_change_any_scores():
    method = object.__new__(ParentNavigationBridge)
    method.vectors, method.parent, method.words = np.eye(2), np.array([1, 1]), [set(), set()]
    pool = Pool([1, 0], {}, np.array([0.5, 0.4]))
    assert np.array_equal(method.rank_with_parents((np.ones(2), [], np.ones((1, 2))), pool).relevance,
                          pool.relevance)
