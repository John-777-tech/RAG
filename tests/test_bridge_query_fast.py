"""Differential checks for exact lazy gating, bounds and vector reuse."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from rag_base import bridge_retrieval as br
from rag_base import bridge_query_fast as fast
from rag_base.bridge_enhancements import BridgeConfig, cosine_similarity_batch, embedding_to_lsh_signature
from trag_tree.abstract_node import AbstractNode


@pytest.fixture(autouse=True)
def reset():
    br.clear_bridge_retrieval_caches()
    yield
    br.clear_bridge_retrieval_caches()


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_lazy_topk_matches_exhaustive_gating_including_signed_ids_and_ties(seed, batch_size):
    rng = np.random.default_rng(seed)
    entities = [f"entity {i}" for i in range(7)]
    query = "full query"
    vectors = {f"context {i}": rng.normal(size=12) for i in range(4)}
    vectors[query] = rng.normal(size=12)
    contexts = {entity: [query if i % 3 == 0 else f"context {i % 4}", f"context {(i + 1) % 4}"] for i, entity in enumerate(entities)}
    nodes, abstracts = [], {}
    for i in range(70):
        pair_id = i if i % 2 else -(2**62) + i
        node = AbstractNode(pair_id, str(i), [i], level=i % 3)
        for entity in entities:
            if rng.random() < .4:
                node.add_entity(entity, score=float(rng.choice([.2, .5, 1.])))
                node.entity_context_signatures[entity] = tuple(int(value) for value in rng.integers(0, 2**32, size=2))
        vector = rng.normal(size=12) if i % 11 else np.zeros(12)
        if i in (1, 2):
            vector = np.ones(12)
            node.level = 0
            node.entity_scores = {entity: 1. for entity in entities}
            for entity in entities:
                node.entity_context_signatures.setdefault(entity, (0,))
        abstracts[pair_id] = {"embedding": vector.tolist()}
        nodes.append(node)
    cache = br.BridgeRecordCache(abstracts=abstracts)
    calls = []
    def encode(texts, **kwargs):
        calls.extend(texts)
        return np.stack([vectors[text] for text in texts])
    model = SimpleNamespace(encode=encode)
    forest = [SimpleNamespace(get_all_nodes=lambda: {n.pair_id: n for n in nodes})]
    query_vector = vectors[query] / np.linalg.norm(vectors[query])
    vectors[query] = query_vector
    config = BridgeConfig(initial_abstract_k=7, semantic_hamming_threshold=.40)
    pairs = [(entity, [n.pair_id for n in nodes if entity in n.entity_scores] + [nodes[-1].pair_id]) for entity in entities]
    by_id = {n.pair_id: n for n in nodes}
    def windows(query, entity, **kwargs):
        return [{"text": text} for text in contexts[entity]]
    with patch.object(br, "local_contexts", side_effect=windows), patch.object(fast, "local_contexts", side_effect=windows):
        signatures = br._query_context_signatures(query, entities, model, config)
        passed = set()
        for entity, ids in pairs:
            passed.update(br._semantic_filter_pair_ids(query, entity, ids, by_id, cache, model, config, query_signatures=signatures[entity]))
        candidates = [n for n in nodes if n.pair_id in passed]
        similarities = cosine_similarity_batch(query_vector, [abstracts[n.pair_id]["embedding"] for n in candidates])
        ranked = sorted(zip(similarities, candidates), key=lambda item: (-(.85 * item[0] + .15 * max(item[1].get_entity_score(e, default=0.) for e in entities) - .02 * item[1].get_level()), item[1].pair_id))
        packed = fast.warm_fast_query_cache(forest, nodes, cache, model, br._node_embedding)
        calls.clear()
        selected, stats = fast.select_exact_seeds(query, query_vector, True, entities, pairs, packed, model, config,
                                                 context_batch_size=batch_size)
    assert [n.pair_id for n in selected] == [n.pair_id for _, n in ranked[:7]]
    assert query not in calls and len(calls) == len(set(calls))
    all_positions = np.arange(len(nodes))
    expected = cosine_similarity_batch(query_vector, [abstracts[n.pair_id]["embedding"] for n in nodes])
    assert np.array_equal(fast._cosines(query_vector, all_positions, packed), expected)


def test_stops_before_irrelevant_windows_and_reuses_only_certified_query():
    vector = np.asarray([1., 0.])
    signature = embedding_to_lsh_signature(vector)
    nodes = [AbstractNode(i, str(i), [i]) for i in range(5)]
    for i, node in enumerate(nodes):
        entity = "apple" if i < 3 else "fruit"
        node.add_entity(entity, score=1.)
        node.entity_context_signatures = {entity: [signature]}
    cache = br.BridgeRecordCache(abstracts={n.pair_id: {"embedding": [1., 0.] if n.pair_id < 3 else [0., 1.]} for n in nodes})
    model = SimpleNamespace(encode=lambda texts, **kw: np.stack([vector for _ in texts]))
    forest = [SimpleNamespace()]
    packed = fast.warm_fast_query_cache(forest, nodes, cache, model, br._node_embedding)
    contexts = {"apple": [{"text": "apple query"}], "fruit": [{"text": "different window"}]}
    with patch.object(fast, "local_contexts", side_effect=lambda query, entity, **kw: contexts[entity]), patch.object(model, "encode", wraps=model.encode) as encode:
        selected, stats = fast.select_exact_seeds("apple query", vector, True, ["apple", "fruit"],
            [("apple", [0, 1, 2]), ("fruit", [3, 4])], packed, model, BridgeConfig(initial_abstract_k=2))
        assert [n.pair_id for n in selected] == [0, 1]
        assert encode.call_count == 0
        assert stats["available_context_texts"] == 2 and stats["evaluated_context_texts"] == 1
        assert stats["retained_entity_abstract_pairs"] is None
        _, stats = fast.select_exact_seeds("apple query", vector, False, ["apple", "fruit"],
            [("apple", [0, 1, 2]), ("fruit", [3, 4])], packed, model, BridgeConfig(initial_abstract_k=2))
        assert encode.call_count == 1 and not stats["query_vector_reused"]


def test_missing_persistent_fingerprint_raises_and_cache_clears():
    node = AbstractNode(0, "apple", [0])
    node.add_entity("apple", score=1.)
    cache = br.BridgeRecordCache(abstracts={0: {"embedding": [1., 0.]}})
    model, forest = SimpleNamespace(), [SimpleNamespace()]
    packed = fast.warm_fast_query_cache(forest, [node], cache, model, br._node_embedding)
    with pytest.raises(RuntimeError, match="Missing entity-local"):
        fast.select_exact_seeds("apple", [1., 0.], True, ["apple"], [("apple", [0])], packed, model, BridgeConfig())
    node.entity_context_signatures = {"apple": [0]}
    br.clear_bridge_retrieval_caches()
    assert fast.warm_fast_query_cache(forest, [node], cache, model, br._node_embedding) is not packed


def test_compatibility_context_encoder_reuses_query_with_explicit_contract():
    model = SimpleNamespace(encode=lambda *a, **kw: pytest.fail("Unexpected encoder call"))
    with patch.object(br, "local_contexts", return_value=[{"text": "apple query"}]):
        values = br._query_context_signatures("apple query", ["apple"], model, BridgeConfig(),
            query_embedding=[1., 0.], query_embedding_normalized=True)
    assert values["apple"] == [embedding_to_lsh_signature([1., 0.])]


def test_native_ranking_refines_near_ties_and_cancellation():
    rng = np.random.default_rng(71)
    vectors = rng.normal(size=(30, 384))
    vectors[1] = vectors[0] + 1e-15
    vectors[2] = vectors[0]
    vectors[3] = 0.
    nodes = [AbstractNode(i - 15, str(i), [i]) for i in range(len(vectors))]
    cache = br.BridgeRecordCache(abstracts={n.pair_id: {"embedding": vector.tolist()} for n, vector in zip(nodes, vectors)})
    model, forest = SimpleNamespace(), [SimpleNamespace()]
    packed = fast.warm_fast_query_cache(forest, nodes, cache, model, br._node_embedding)
    query = vectors[0] / np.linalg.norm(vectors[0])
    ids = np.asarray([n.pair_id for n in nodes])
    positions = np.arange(len(nodes))
    order, refined = fast._rank_candidates(query, ids, positions, np.zeros(len(nodes)), packed)
    exact = cosine_similarity_batch(query, [v.tolist() for v in vectors])
    assert list(order) == sorted(range(len(nodes)), key=lambda i: (-.85 * exact[i], ids[i]))
    assert refined >= 3


def test_context_encoder_keeps_generic_models_on_original_backend():
    from rag_base.context_encoder import prepare_context_encoder
    model = SimpleNamespace(encode=lambda texts, **kw: np.ones((len(texts), 2)))
    encoder = prepare_context_encoder(model)
    assert encoder.backend == "sentence-transformers"
    assert encoder.encode(["context"]).tolist() == [[1., 1.]]


def test_byte_popcount_matches_python_for_all_bytes_uint64_and_noncontiguous(monkeypatch):
    monkeypatch.delattr(fast.np,'bitwise_count',raising=False)
    values=np.concatenate([np.arange(256,dtype=np.uint64),np.array([0,2**32-1,2**63,2**64-1],dtype=np.uint64)])
    rng=np.random.default_rng(191)
    values=np.concatenate([values,rng.integers(0,2**64,size=1000,dtype=np.uint64)])
    for array in [values,values[::3],values.reshape(20,63),np.array(2**64-1,dtype=np.uint64),np.empty((0,3),dtype=np.uint64)]:
        expected=np.asarray([int(v).bit_count() for v in array.flat],dtype=np.uint8).reshape(array.shape)
        np.testing.assert_array_equal(fast._bit_counts(array),expected)


def test_context_encoder_runtime_failure_falls_back_without_losing_query():
    from rag_base.context_encoder import ContextEncoder
    import torch
    model = SimpleNamespace(tokenize=lambda texts: {"input_ids": torch.ones((1, 2), dtype=torch.long),
        "attention_mask": torch.ones((1, 2), dtype=torch.long)}, encode=lambda texts, **kw: np.asarray([[1., 0.]]))
    def failed(*args):
        raise RuntimeError("Unsupported traced input")
    encoder = ContextEncoder(model, failed, torch)
    assert encoder.encode(["context"]).tolist() == [[1., 0.]]
    assert encoder.backend == "sentence-transformers"
