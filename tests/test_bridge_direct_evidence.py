import numpy as np
import tiktoken

from rag_base.bridge_coverage import CoverageCandidates, HEADING
from rag_base.bridge_direct_evidence import DirectEvidenceConfig, comparison_facets, repair_direct_evidence
from rag_base.bridge_evidence_repair import EvidenceRepairConfig


class StubRanker:
    config = DirectEvidenceConfig()

    def scores(self, asks, passages):
        assert asks == ["When did site certification finish?"] * 3
        return [0.52, 0.12, 0.82]


def test_direct_evidence_adds_the_answer_bearing_span_instead_of_the_topical_distractor():
    question = "When did site certification finish?"
    encoding = tiktoken.get_encoding("cl100k_base")
    blocks = ["C0\nSite certification was delayed.", "C1\nSite certification describes the program.",
              "C2\nThe site completed certification in June 2024."]
    old_scores = np.array([0.55, 1.0, 0.65])
    pool = CoverageCandidates(
        [4, 6, 9], blocks, np.eye(3), old_scores, old_scores[:, None], old_scores[:, None],
        [set()] * 3, [set()], {}, set(), False,
    )
    initial = HEADING + blocks[0]
    result, report = repair_direct_evidence(
        question, [question], pool, ([0], initial, len(encoding.encode(initial))),
        encoding, 100, EvidenceRepairConfig(), StubRanker(),
    )
    assert result[0] == [0, 2]
    assert blocks[2] in result[1] and blocks[1] not in result[1]
    assert result[2] == len(encoding.encode(result[1])) <= 100
    assert report["direct_support_after"] > report["direct_support_before"]


def test_direct_evidence_keeps_original_prompt_when_no_candidate_provides_strong_support():
    class WeakRanker(StubRanker):
        def scores(self, asks, passages):
            return [0.18, 0.40]

    question = "When did site certification finish?"
    encoding = tiktoken.get_encoding("cl100k_base")
    blocks = ["C0\nSite began certification.", "C1\nThe certification scheme contains annual checks."]
    scores = np.array([0.2, 0.9])
    pool = CoverageCandidates(
        [4, 6], blocks, np.eye(2), scores, scores[:, None], scores[:, None],
        [set()] * 2, [set()], {}, set(), False,
    )
    context = HEADING + blocks[0]
    initial = [0], context, len(encoding.encode(context))
    result, report = repair_direct_evidence(
        question, [question], pool, initial, encoding, 100, EvidenceRepairConfig(), WeakRanker(),
    )
    assert result == initial
    assert report["added"] == report["replaced"] == 0


def test_comparison_facets_keep_both_operands_and_skip_non_comparative_questions():
    assert comparison_facets(["Which model best estimates annual output?"]) == []
    aspects = comparison_facets([
        "Compare the renewable energy share for domestic transport, compared to the corresponding share for industrial heating.",
    ])
    assert len(aspects) == 2
    assert "domestic transport" in aspects[0] and "industrial heating" in aspects[1]
