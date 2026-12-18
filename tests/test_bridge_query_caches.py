"""Static index reuse and query-local context encoding must preserve retrieval."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from rag_base import bridge_retrieval as br
from rag_base.bridge_enhancements import BridgeConfig, embedding_to_lsh_signature
from trag_tree.abstract_node import AbstractNode
from trag_tree.abstract_tree import AbstractTree


@pytest.fixture(autouse=True)
def clear_caches():
    br.clear_bridge_retrieval_caches()
    yield
    br.clear_bridge_retrieval_caches()


def test_static_maps_reuse_scopes_and_preserve_original_order():
    paths = ["set/b", "set/a", "set/b", "set/a/child", "set/ab", ""]
    nodes = [AbstractNode(i, str(i), [i], metadata={"subfolder_path": path}) for i, path in enumerate(paths)]
    tree = AbstractTree(nodes, build_hierarchy=False)
    forest = [tree]
    with patch.object(tree, "get_all_nodes", wraps=tree.get_all_nodes) as scan:
        full = br._forest_node_maps(forest)
        for scope in ("set/a", "set", "set/a/child/deeper", "unseen", "set/a/../a"):
            mapping, scoped = br._forest_node_maps(forest, scope)
            expected = [node for node in nodes if br._path_matches(node.meta["subfolder_path"], scope)]
            assert scoped == expected
            assert mapping == {node.get_pair_id(): node for node in expected}
        first = br._forest_node_maps(forest, "set/a")
        second = br._forest_node_maps(forest, "set/a/../a")
        assert first is second
        assert br._forest_node_maps(forest)[0] is full[0]
        assert scan.call_count == 1


def test_replaced_forest_and_explicit_invalidation_do_not_reuse_old_nodes():
    first = AbstractNode(7, "first", [0])
    second = AbstractNode(7, "replacement", [1])
    forest = [AbstractTree([first], build_hierarchy=False)]
    replacement = [AbstractTree([second], build_hierarchy=False)]
    assert br._forest_node_maps(forest)[0][7] is first
    assert br._forest_node_maps(replacement)[0][7] is second
    # In-place index changes require the same explicit invalidation as vectors.
    forest[0].nodes[7] = second
    br.clear_bridge_retrieval_caches()
    assert br._forest_node_maps(forest)[0][7] is second


def test_concurrent_static_map_requests_scan_each_tree_once():
    node = AbstractNode(0, "source", [0], metadata={"subfolder_path": "set/a"})
    tree = AbstractTree([node], build_hierarchy=False)
    forest = [tree]
    with patch.object(tree, "get_all_nodes", wraps=tree.get_all_nodes) as scan:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: br._forest_node_maps(forest, "set/a"), range(32)))
        assert all(value is results[0] for value in results)
        assert scan.call_count == 1


def test_contexts_are_deduplicated_batched_and_isolated_between_queries():
    class Model:
        def __init__(self, sign):
            self.sign = sign
            self.calls = []

        def encode(self, texts, **kwargs):
            self.calls.append((list(texts), kwargs))
            return np.asarray([[self.sign, 0.] for _ in texts])

    config = BridgeConfig()
    contexts = {"apple": [{"text": "shared"}, {"text": "apple local"}],
                "fruit": [{"text": "shared"}, {"text": "fruit local"}], "missing": []}
    model = Model(1.)
    with patch.object(br, "local_contexts", side_effect=lambda query, entity, **kw: contexts[entity]):
        with patch.object(br, "embedding_to_lsh_signature", wraps=embedding_to_lsh_signature) as fingerprint:
            actual = br._query_context_signatures("q", contexts, model, config)
            assert fingerprint.call_count == 3
        assert model.calls == [(["shared", "apple local", "fruit local"], {"normalize_embeddings": True})]
        assert actual["apple"][0] == actual["fruit"][0] and actual["missing"] == []
        other = Model(-1.)
        changed = br._query_context_signatures("q", contexts, other, config)
        assert changed["apple"] != actual["apple"]
        assert len(other.calls) == 1
        br._query_context_signatures("q", contexts, model, config)
        assert len(model.calls) == 2  # No global cache of query text/vector state.


def test_retrieval_encodes_shared_context_once_and_skips_out_of_scope_hits():
    query = "apple fruit pear"
    nodes = [AbstractNode(i, name, [i], metadata={"subfolder_path": path})
             for i, (name, path) in enumerate([("apple", "set/a"), ("fruit", "set/a"), ("pear", "set/b")])]
    signature = embedding_to_lsh_signature([1., 0.])
    for node in nodes:
        node.add_entity(node.content, score=1.)
        node.entity_context_signatures = {node.content: [signature]}
    rows = []
    for node in nodes:
        rows.extend([([1., 0.], {"type": "tree_node", "pair_id": str(node.pair_id)}),
                     ([1., 0.], {"type": "raw_chunk", "chunk_id": str(node.pair_id),
                                "content": node.content, "subfolder_path": node.meta["subfolder_path"]})])
    db = SimpleNamespace(extract_data=lambda table: iter(rows))
    model = SimpleNamespace(encode=lambda texts, **kwargs: np.asarray([[1., 0.] for _ in texts]))
    nlp = lambda _: SimpleNamespace(ents=[SimpleNamespace(text=n.content, label_="EXTRA") for n in nodes])
    lookups = []
    def lookup(entity):
        lookups.append(entity)
        return [{"apple": 0, "fruit": 1, "pear": 2}[entity]]

    with patch.object(model, "encode", wraps=model.encode) as encode:
        result = br.retrieve_bridge_context(query=query, query_embedding=[1., 0.], db=db,
            table_name="test", forest=[AbstractTree(nodes, build_hierarchy=False)], nlp=nlp,
            embed_model=model, k=3, subfolder_path="set/a", max_hierarchy_depth=0,
            config=BridgeConfig(adaptive_traversal=False, contextual_fingerprints=True,
                                semantic_hamming_threshold=0.), lookup_pair_ids=lookup)
        assert encode.call_count == 1
        assert encode.call_args.args[0] == [query]
    assert lookups == ["apple", "fruit", "pear"]
    assert [row["content"] for row in result.chunks] == ["apple", "fruit"]
    assert result.entities == ["apple", "fruit", "pear"]
    assert br.get_query_diagnostics()["raw_entity_abstract_pairs"] == 2


def test_empty_query_contexts_do_not_call_encoder_and_zero_signature_is_valid():
    model = SimpleNamespace(encode=lambda *args, **kwargs: pytest.fail("Unexpected encode"))
    with patch.object(br, "local_contexts", return_value=[]):
        assert br._query_context_signatures("none", ["absent"], model, BridgeConfig()) == {"absent": []}
    node = AbstractNode(0, "apple", [0])
    node.add_entity("apple", score=1.)
    node.entity_context_signatures = {"apple": [0]}
    assert br._semantic_filter_pair_ids("q", "apple", [0], {0: node}, br.BridgeRecordCache(),
        model, BridgeConfig(semantic_hamming_threshold=0.), query_signatures=[0]) == [0]
