from types import SimpleNamespace

import numpy as np
import tiktoken

from rag_base.bridge_coverage import AdaptiveCoverage, CoverageConfig, HEADING, query_facets, select_passages
from rag_base.bridge_evidence_repair import repair_evidence


def test_selection_covers_complementary_content_and_counts_serialized_tokens():
    encoding = tiktoken.get_encoding("cl100k_base")
    config = CoverageConfig(max_passages=2, max_context_tokens=80)
    blocks = ["[C1]\nFirst item's sales figures.", "[C2]\nThe same item's sales figures.",
              "[C3]\nSecond item's sales figures."]
    vectors = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scores = np.asarray([0.90, 0.89, 0.85])
    support = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    selected, text, tokens = select_passages(blocks, vectors, scores, support, encoding, config)

    assert selected == [0, 2]
    assert tokens == len(encoding.encode(text)) <= config.max_context_tokens
    assert all(blocks[i] in text for i in selected)


def test_facets_keep_ends_and_ignore_duplicate_rows():
    text = "Alpha revenue\nAlpha revenue\nBeta revenue\nGamma revenue"
    assert query_facets(text, 2) == ["Alpha revenue", "Gamma revenue"]


def test_adaptive_selection_stops_when_no_additional_terms_are_covered():
    encoding = tiktoken.get_encoding("cl100k_base")
    vectors = np.ones((3, 1), dtype=np.float32)
    semantic = np.full((3, 1), 0.5, dtype=np.float32)
    relevance = np.array([0.7, 0.7, 0.7])
    matches = np.array([[True, False], [True, False], [False, True]])
    adaptive = AdaptiveCoverage(semantic, matches, np.array([0.5, 0.5]), 0.3, 0.01)
    blocks = ["C0\nRevenue appeared.", "C1\nRevenue repeated.", "C2\nExpense appeared."]

    selected, text, tokens = select_passages(
        blocks, vectors, relevance, semantic, encoding, CoverageConfig(), adaptive=adaptive,
    )

    assert selected == [0, 2]
    assert tokens == len(encoding.encode(text))


def test_adaptive_selection_can_exceed_the_fixed_twelve_passage_limit():
    encoding = tiktoken.get_encoding("cl100k_base")
    n = 14
    vectors = np.ones((n, 1), dtype=np.float32)
    semantic = np.full((n, 1), 0.5, dtype=np.float32)
    relevance = np.full(n, 0.7)
    adaptive = AdaptiveCoverage(semantic, np.eye(n, dtype=bool), np.full(n, 1 / n), 0.3, 0.01)
    blocks = [f"C{i}\nUnique passage number {i}." for i in range(n)]

    fixed, _, _ = select_passages(blocks, vectors, relevance, semantic, encoding, CoverageConfig())
    selected, text, tokens = select_passages(
        blocks, vectors, relevance, semantic, encoding, CoverageConfig(), adaptive=adaptive,
    )

    assert len(fixed) == 12 and len(selected) == n
    assert tokens == len(encoding.encode(text))


def test_evidence_repair_adds_a_missing_facet_and_leaves_a_sufficient_prompt_unchanged():
    encoding = tiktoken.get_encoding("cl100k_base")
    pool = SimpleNamespace(
        blocks=["[C0]\nFiscal revenue.", "[C1]\nOperating expenses."],
        support=np.array([[1.0, 0.0], [0.0, 1.0]]),
        relevance=np.array([1.0, 0.8]),
    )
    original = HEADING + pool.blocks[0]
    before = [0], original, len(encoding.encode(original))
    after, report = repair_evidence(pool, before, encoding, 100)
    selected, context, tokens = after
    assert selected == [0, 1]
    assert context.startswith(original)
    assert tokens == len(encoding.encode(context)) <= 100
    assert report == {"added": 1, "replaced": 0, "unmet_before": 1, "unmet_after": 0}
    assert repair_evidence(pool, after, encoding, 100)[0] == after


def test_evidence_repair_replaces_redundant_evidence_without_losing_a_supported_facet():
    encoding = tiktoken.get_encoding("cl100k_base")
    blocks = ["[C0]\nStrong evidence for revenue.", "[C1]\n" + "Repeated evidence. " * 15,
              "[C2]\n" + "New evidence about operating expenses. " * 4]
    pool = SimpleNamespace(blocks=blocks, support=np.array([[1.0, 0.0], [0.6, 0.0], [0.0, 1.0]]),
                           relevance=np.array([1.0, 0.4, 0.8]))
    original = HEADING + "\n\n---\n\n".join(blocks[:2])
    budget = len(encoding.encode(original))
    assert len(encoding.encode(original + "\n\n---\n\n" + blocks[2])) > budget
    (selected, context, tokens), report = repair_evidence(pool, ([0, 1], original, budget), encoding, budget)
    assert selected == [0, 2]
    assert blocks[0] in context and blocks[2] in context
    assert tokens == len(encoding.encode(context)) <= budget
    assert report == {"added": 0, "replaced": 1, "unmet_before": 1, "unmet_after": 0}
