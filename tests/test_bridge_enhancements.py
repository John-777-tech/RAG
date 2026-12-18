import unittest
from unittest.mock import patch

import numpy as np

from rag_base.bridge_enhancements import (
    adaptive_chunk_groups,
    classify_query_traversal,
    compute_entity_abstract_scores,
    cosine_similarity,
    cosine_similarity_batch,
    embedding_to_lsh_signature,
    expand_nodes_bounded,
    normalized_hamming_distance,
    warm_cosine_vectors,
)
from entity.ruler import enhance_spacy
from trag_tree.abstract_node import AbstractNode
from trag_tree.abstract_tree import AbstractTree


def reference_signature(vector, bits, seed):
    signature = 0
    mask = (1 << 64) - 1
    for bit in range(bits):
        state = (seed ^ ((bit + 1) * 0x9E3779B97F4A7C15)) & mask
        projection = 0.0
        for value in vector:
            state ^= (state << 13) & mask
            state ^= state >> 7
            state ^= (state << 17) & mask
            projection += float(value) if state & 1 else -float(value)
        if projection >= 0.0:
            signature |= 1 << bit
    return signature


class BridgeEnhancementTests(unittest.TestCase):
    def test_batched_cosine_preserves_scores_and_ranking(self):
        rng = np.random.default_rng(7)
        rights = [rng.normal(size=384).tolist() for _ in range(35)]
        rights += [rights[0], [0.0] * 384, [], [1.0, 2.0]]
        cache = {}
        warm_cosine_vectors(rights, cache)
        for left in [rng.normal(size=384).tolist(), [0.0] * 384, [1e16, 1.0, -1e16, -1.0] * 96]:
            expected = [cosine_similarity(left, right) for right in rights]
            actual = cosine_similarity_batch(left, rights, cache=cache, batch_size=7)
            self.assertEqual(actual, expected)
            self.assertEqual(
                sorted(range(len(actual)), key=actual.__getitem__, reverse=True),
                sorted(range(len(expected)), key=expected.__getitem__, reverse=True),
            )

    def test_batched_cosine_falls_back_without_numpy(self):
        left = [1.0, 0.5, -0.2]
        rights = [[0.1, 0.2, 0.3], [0.0] * 3, [], [1.0]]
        with patch.dict("sys.modules", {"numpy": None}):
            self.assertEqual(cosine_similarity_batch(left, rights), [cosine_similarity(left, right) for right in rights])

    def test_fast_signatures_match_original_bits_including_cancellation(self):
        rng = np.random.default_rng(42)
        vectors = [
            [], [0.0] * 384,
            [1e16, 1.0, -1e16, -1.0] * 96,
            [1e-300, -1e-300, 0.0, -0.0] * 96,
        ] + [rng.normal(size=384).tolist() for _ in range(30)]
        for bits in (16, 32, 64):
            for seed in (0xB1D63, 7):
                for vector in vectors:
                    expected = reference_signature(vector, bits, seed) if vector else 0
                    self.assertEqual(embedding_to_lsh_signature(np.asarray(vector), bits, seed), expected)

    def test_signature_fallback_without_numpy_preserves_bits(self):
        vector = [1e16, 1.0, -1e16, -0.5, 0.0]
        with patch.dict("sys.modules", {"numpy": None}):
            self.assertEqual(embedding_to_lsh_signature(vector), reference_signature(vector, 32, 0xB1D63))

    def test_cosine_similarity_accepts_numpy_embeddings(self):
        groups = adaptive_chunk_groups(
            np.asarray([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]]),
            min_window=1,
            max_window=2,
            similarity_threshold=0.8,
        )
        self.assertEqual(groups, [[0, 1], [2]])

    def test_adaptive_window_keeps_semantic_boundary(self):
        embeddings = [
            [1.0, 0.0],
            [0.99, 0.01],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.01, 0.99],
        ]
        self.assertEqual(
            adaptive_chunk_groups(
                embeddings,
                min_window=2,
                max_window=3,
                similarity_threshold=0.8,
            ),
            [[0, 1, 2], [3, 4]],
        )

    def test_entity_score_discounts_ubiquitous_terms(self):
        scores = compute_entity_abstract_scores(
            {
                0: "virus virus treatment",
                1: "virus overview",
                2: "BRCA1 mutation evidence",
            },
            ["virus", "BRCA1"],
        )
        self.assertGreater(scores["brca1"][2], scores["virus"][0])

    def test_entity_score_can_be_limited_to_known_links(self):
        scores = compute_entity_abstract_scores(
            {0: "BRCA1 evidence", 1: "BRCA1 should not be rescanned"},
            ["BRCA1"],
            entity_pair_ids={"brca1": [0]},
        )
        self.assertEqual(set(scores["brca1"]), {0})

    def test_phrase_matcher_preserves_overlapping_configured_entities(self):
        nlp = enhance_spacy(["heart", "heart failure"], language="en")
        doc = nlp.make_doc("Heart failure")
        ruler = nlp.get_pipe("entity_ruler")
        matches = {
            doc[start:end].text.casefold()
            for _, start, end in ruler.phrase_matcher(doc)
        }
        self.assertEqual(matches, {"heart", "heart failure"})

    def test_lsh_signature_is_deterministic(self):
        vector = [0.1, 0.5, -0.2, 0.7]
        left = embedding_to_lsh_signature(vector, bits=32)
        right = embedding_to_lsh_signature(vector, bits=32)
        self.assertEqual(left, right)
        self.assertEqual(normalized_hamming_distance(left, right, bits=32), 0.0)

    def test_query_intent_controls_direction(self):
        self.assertEqual(classify_query_traversal("Give an overview", 3).up_depth, 3)
        self.assertEqual(classify_query_traversal("What is the parameter?", 2).down_depth, 1)
        mixed = classify_query_traversal("Compare the cause and effect", 3)
        self.assertEqual((mixed.up_depth, mixed.down_depth), (2, 2))

    def test_bottom_up_tree_has_real_summary_levels_and_bounded_expansion(self):
        leaves = [
            AbstractNode(pair_id=index, content=f"leaf {index}", chunk_ids=[index])
            for index in range(11)
        ]
        tree = AbstractTree(
            leaves,
            branching_factor=5,
            use_llm=False,
        )
        self.assertEqual(tree.get_root().get_level(), 2)
        self.assertEqual(tree.get_root().get_chunk_ids(), list(range(11)))
        expanded = expand_nodes_bounded([leaves[0]], up_depth=1, down_depth=0)
        self.assertEqual(len(expanded), 2)
        self.assertNotIn(tree.get_root(), expanded)


if __name__ == "__main__":
    unittest.main()

