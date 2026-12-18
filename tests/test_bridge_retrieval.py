import unittest
import os
from contextlib import nullcontext
from unittest.mock import patch

from rag_base.bridge_enhancements import BridgeConfig, cosine_similarity
from rag_base.bridge_retrieval import (
    BridgeRecordCache,
    _node_signature,
    build_layered_bridge_prompt,
    clear_bridge_retrieval_caches,
    retrieve_bridge_context,
    warm_bridge_forest,
)
from trag_tree.abstract_node import AbstractNode
from trag_tree.abstract_tree import AbstractTree


class FakeDB:
    def __init__(self, rows):
        self.rows = rows

    def extract_data(self, table_name):
        return iter(self.rows)


class FakeEmbedModel:
    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([1.0, 0.0] if "apple" in lowered else [0.0, 1.0])
        return vectors


class FakeEntity:
    def __init__(self, text):
        self.text = text
        self.label_ = "EXTRA"


class FakeDoc:
    def __init__(self, entities):
        self.ents = entities


class FakeNLP:
    def __call__(self, text):
        return FakeDoc([FakeEntity("apple")])


class BridgeRetrievalTests(unittest.TestCase):
    def setUp(self):
        clear_bridge_retrieval_caches()
        env = patch.dict(os.environ, {"BRIDGE_CONTEXTUAL_FINGERPRINTS": "0", "BRIDGE_STRICT_PROVENANCE": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_batched_retrieval_matches_scalar_candidates_scores_and_context(self):
        class TwoEntities:
            def __call__(self, text):
                return FakeDoc([FakeEntity("apple"), FakeEntity("fruit")])

        class CaptureEmbed(FakeEmbedModel):
            def __init__(self):
                self.inputs = []

            def encode(self, texts, normalize_embeddings=True):
                self.inputs.extend(texts)
                return super().encode(texts, normalize_embeddings=normalize_embeddings)

        leaves = [AbstractNode(i, f"apple evidence {i}", [i]) for i in range(40)]
        forest = [AbstractTree([node], use_llm=False) for node in leaves]
        rows = []
        for i in range(40):
            vector = [float(i + 1), float((i * 7) % 11), 0.3]
            rows.extend([
                (vector, {"type": "raw_chunk", "chunk_id": str(i), "content": f"evidence {i}"}),
                (vector, {"type": "tree_node", "pair_id": str(i), "content": leaves[i].content}),
            ])
        snapshots = []
        for scalar in (True, False):
            clear_bridge_retrieval_caches()
            model = CaptureEmbed()
            def reference(left, rights, **kwargs):
                return [cosine_similarity(left, right) for right in rights]
            with (patch("rag_base.bridge_retrieval.cosine_similarity_batch", reference) if scalar else nullcontext()):
                result = retrieve_bridge_context(
                    query="apple and fruit", query_embedding=[0.4, 0.9, 0.1],
                    db=FakeDB(rows), table_name="differential", forest=forest,
                    nlp=TwoEntities(), embed_model=model, k=10, max_hierarchy_depth=0,
                    config=BridgeConfig(adaptive_traversal=False, semantic_hamming_threshold=1.0, contextual_fingerprints=False),
                    lookup_pair_ids=lambda entity: list(range(40)),
                )
            self.assertEqual(model.inputs, ["apple and fruit\nEntity: apple", "apple and fruit\nEntity: fruit"])
            snapshots.append(([(r["chunk_id"], r["similarity"]) for r in result.chunks], result.global_abstracts, result.relational_abstracts, result.candidate_chunk_count))
        self.assertEqual(snapshots[0], snapshots[1])

    def test_warm_signatures_reuse_zero_and_clear_between_datasets(self):
        node = AbstractNode(0, "apple", [0])
        tree = AbstractTree([node], use_llm=False)
        cache = BridgeRecordCache(abstracts={0: {"embedding": [1.0, 0.0]}})
        model = FakeEmbedModel()
        with patch("rag_base.bridge_retrieval.embedding_to_lsh_signature", return_value=0) as signature:
            warm_bridge_forest([tree], cache, model)
            self.assertEqual(_node_signature(node, cache, model, 32), 0)
            self.assertEqual(signature.call_count, 1)
            _node_signature(node, cache, model, 16)
            self.assertEqual(signature.call_count, 2)
            clear_bridge_retrieval_caches()
            _node_signature(node, cache, model, 32)
            self.assertEqual(signature.call_count, 3)

    def test_candidate_only_retrieval_and_layered_prompt(self):
        leaves = [
            AbstractNode(0, "apple nutrition", [0]),
            AbstractNode(1, "football result", [1]),
        ]
        leaves[0].add_entity("apple", score=0.9)
        tree = AbstractTree(leaves, use_llm=False, branching_factor=5)
        rows = [
            ([1.0, 0.0], {"type": "raw_chunk", "chunk_id": "0", "content": "apple fact"}),
            ([0.0, 1.0], {"type": "raw_chunk", "chunk_id": "1", "content": "football fact"}),
            ([1.0, 0.0], {"type": "tree_node", "pair_id": "0", "content": "apple nutrition"}),
            ([0.0, 1.0], {"type": "tree_node", "pair_id": "1", "content": "football result"}),
        ]
        config = BridgeConfig(
            contextual_fingerprints=False,
            adaptive_traversal=False,
            semantic_hamming_threshold=1.0,
            semantic_min_keep=1,
        )
        result = retrieve_bridge_context(
            query="What is apple nutrition?",
            query_embedding=[1.0, 0.0],
            db=FakeDB(rows),
            table_name="test",
            forest=[tree],
            nlp=FakeNLP(),
            embed_model=FakeEmbedModel(),
            k=1,
            max_hierarchy_depth=0,
            config=config,
            lookup_pair_ids=lambda entity: [0],
        )
        self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], ["0"])
        self.assertEqual(result.candidate_chunk_count, 1)
        prompt = build_layered_bridge_prompt(
            "What is apple nutrition?",
            result.chunks,
            result.global_abstracts,
            result.relational_abstracts,
        )
        self.assertIn("[Global Background]", prompt)
        self.assertIn("[Logical Relations and Local Abstracts]", prompt)
        self.assertIn("[Factual Evidence]", prompt)
        self.assertIn("apple fact", prompt)

    def test_document_set_filter_applies_to_abstracts_and_fallback(self):
        leaves = [
            AbstractNode(0, "apple allowed", [0], metadata={"subfolder_path": "Academia/set_a"}),
            AbstractNode(1, "apple forbidden", [1], metadata={"subfolder_path": "Academia/set_b"}),
        ]
        forest = [AbstractTree([node], use_llm=False) for node in leaves]
        rows = [
            ([1.0, 0.0], {"type": "raw_chunk", "chunk_id": str(i), "content": node.content, "subfolder_path": node.meta["subfolder_path"]})
            for i, node in enumerate(leaves)
        ]
        result = retrieve_bridge_context(
            query="What is apple?", query_embedding=[1.0, 0.0],
            db=FakeDB(rows), table_name="test", forest=forest, nlp=FakeNLP(),
            embed_model=FakeEmbedModel(), k=1, max_hierarchy_depth=1,
            subfolder_path="Academia/set_a", lookup_pair_ids=lambda entity: [1],
        )
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.chunks[0]["content"], "apple allowed")
        self.assertNotIn("apple forbidden", result.relational_abstracts)

    def test_source_file_filter_keeps_fallback_within_the_questions_document_list(self):
        scope = "Academia/set_a"
        paths = [scope + "/e\u0301.txt", scope + "/unlisted.txt"]
        leaves = [
            AbstractNode(i, text, [i], metadata={"subfolder_path": scope, "source_file": paths[i]})
            for i, text in enumerate(("apple authorized", "apple unlisted"))
        ]
        forest = [AbstractTree([node], use_llm=False) for node in leaves]
        rows = [([1.0, 0.0], {"type": "raw_chunk", "chunk_id": str(i), "content": node.content,
                              "subfolder_path": scope, "source_file": paths[i]})
                for i, node in enumerate(leaves)]
        result = retrieve_bridge_context(
            query="What is apple?", query_embedding=[1.0, 0.0],
            db=FakeDB(rows), table_name="test", forest=forest, nlp=FakeNLP(),
            embed_model=FakeEmbedModel(), k=2, subfolder_path=scope,
            source_files={scope + "/é.txt"}, lookup_pair_ids=lambda entity: [1],
        )
        self.assertTrue(result.used_fallback)
        self.assertEqual([chunk["content"] for chunk in result.chunks], ["apple authorized"])
        self.assertNotIn("apple unlisted", " ".join(result.global_abstracts + result.relational_abstracts))


if __name__ == "__main__":
    unittest.main()

