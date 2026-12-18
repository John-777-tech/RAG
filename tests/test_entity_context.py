import os
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from rag_base.entity_context import (
    ContextFingerprintIndex, EntityImportance, importance_score,
    informative_entity, local_contexts,
)
from rag_base.bridge_enhancements import BridgeConfig, classify_query_traversal
from rag_base.bridge_retrieval import (
    BridgeRecordCache, _semantic_filter_pair_ids, _guided_expansion,
    _bounded_fact_ids, _format_abstract, build_layered_bridge_prompt,
)
from trag_tree.abstract_node import AbstractNode
from trag_tree.abstract_tree import AbstractTree


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.extend(texts)
        return np.asarray([[1., 0.] if "river" in t else [-1., 0.] for t in texts])


def test_source_validation_matches_prepared_parser_boundary_whitespace(tmp_path):
    from rag_base.semantic_index import _source_metadata
    source = tmp_path / "chunks.txt"
    source.with_name("chunks_metadata.json").write_text(json.dumps({"file_chunks_map": {"folder/a.txt": ["alpha\n\ninternal spacing ", " beta\n"]}}))
    records = _source_metadata(source, ["alpha\n\ninternal spacing", "beta"])
    assert len(records) == 2 and records[0]["source_file"] == "folder/a.txt"
    with pytest.raises(RuntimeError, match="Source boundaries"):
        _source_metadata(source, ["alpha internal spacing", "beta"])


def test_importance_threshold_prunes_common_entities_before_summarization():
    assert importance_score("patient", 10, 0, 100, 10000, 10000) < .18
    assert importance_score("brca1", 1, 0, 100, 1, 10000) > .18
    assert not informative_entity("the following")
    scorer = EntityImportance(["the", "patient", "BRCA1"])
    priorities = scorer.fit_groups(["patient BRCA1 mutation"] + ["patient symptom"] * 99, [[i] for i in range(100)])
    assert "brca1" in priorities[0]
    assert all("patient" not in value and "the" not in value for value in priorities)


def test_weighted_priorities_reach_actual_summary_api_before_generation():
    from rag_base.build_index import _generate_abstract_with_llm_uncached
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="BRCA1 evidence"), finish_reason="stop")])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response)))
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test", "BASE_URL": "https://example.invalid/v1", "MODEL_NAME": "test"}), patch("openai.OpenAI", return_value=client):
        captured = []
        def create(**kwargs):
            captured.append(kwargs)
            return response
        client.chat.completions.create = create
        assert _generate_abstract_with_llm_uncached(["BRCA1 evidence"], entity_priorities={"brca1": .72}) == "BRCA1 evidence"
    assert "brca1 [importance=0.7200]" in str(captured[0]["messages"])


def test_local_windows_and_persistent_pair_fingerprints(tmp_path):
    text = "x " * 250 + "bank river flood " * 15 + "y " * 250
    spans = local_contexts(text, "bank", max_chars=160)
    assert spans and all("bank" in span["text"] and len(span["text"]) <= 160 for span in spans)
    assert all(text[span["start"]:span["end"]] == span["text"] for span in spans)
    assert local_contexts(text, "bank", limit=0) == []
    encoder = Encoder()
    path = tmp_path / "contexts.sqlite"
    store = ContextFingerprintIndex(path, encoder="test")
    texts = ["bank river", "bank credit"]
    store.ensure_contexts(texts, encoder)
    store.replace_pairs([("bank", 0, 0, store.context_hash(texts[0]), "A0", 0, 10, .8),
                         ("bank", -9223372036854775807, 0, store.context_hash(texts[1]), "A1", 0, 11, .7)])
    first = store.load_signatures()
    assert first[0]["bank"] != first[-9223372036854775807]["bank"]
    store.close()
    encoder.calls.clear()
    reopened = ContextFingerprintIndex(path, encoder="test")
    reopened.ensure_contexts(texts, encoder)
    assert encoder.calls == []
    assert reopened.load_signatures() == first
    reopened.close()
    with pytest.raises(ValueError, match="configuration mismatch"):
        ContextFingerprintIndex(path, encoder="different")


def test_context_gate_rejects_other_sense_and_cuckoo_false_positive(tmp_path):
    encoder = Encoder()
    store = ContextFingerprintIndex(tmp_path / "c.sqlite", encoder="test")
    store.ensure_contexts(["bank river", "bank credit"], encoder)
    store.replace_pairs([("bank", i, 0, store.context_hash(text), f"A{i}", 0, len(text), .8)
                         for i, text in enumerate(["bank river", "bank credit"])])
    signatures = store.load_signatures()
    nodes = {i: AbstractNode(i, text, [i]) for i, text in enumerate(["bank river", "bank credit", "other"])}
    for i in (0, 1):
        nodes[i].add_entity("bank", score=.8)
        nodes[i].entity_context_signatures = signatures[i]
    config = BridgeConfig(semantic_hamming_threshold=.2)
    retained = _semantic_filter_pair_ids("bank river", "bank", [0, 1, 2], nodes, BridgeRecordCache(), encoder, config)
    assert retained == [0]
    nodes[1].entity_context_signatures = {}
    with pytest.raises(RuntimeError, match="Missing entity-local"):
        _semantic_filter_pair_ids("bank river", "bank", [1], nodes, BridgeRecordCache(), encoder, config)
    store.close()


def test_actual_traversal_stops_and_upward_background_does_not_expand_facts():
    leaves = [AbstractNode(i, f"leaf {i}", [i]) for i in range(30)]
    tree = AbstractTree(leaves, branching_factor=5, use_llm=False)
    nodes = list(tree.get_all_nodes().values())
    cache = BridgeRecordCache(abstracts={n.get_pair_id(): {"embedding": [1., 0.]} for n in nodes})
    plan = classify_query_traversal("Combine information across multiple documents", 3)
    assert (plan.up_depth, plan.down_depth) == (3, 3)
    expanded, factual, actual = _guided_expansion([leaves[0]], plan, [1., 0.], cache, Encoder(), BridgeConfig())
    assert actual["up"] == tree.get_root().get_level() and actual["down"] == 0
    assert len(expanded) > 1 and factual == [leaves[0]]
    cache.abstracts[leaves[0].get_parent().get_pair_id()]["embedding"] = [-1., 0.]
    _, _, stopped = _guided_expansion([leaves[0]], plan, [1., 0.], cache, Encoder(), BridgeConfig())
    assert stopped == {"up": 0, "down": 0}
    ids, skipped = _bounded_fact_ids([tree.get_root(), leaves[0]], [1., 0.], cache, Encoder(), 5)
    assert ids == {0} and skipped == 1
    assert classify_query_traversal("How many shares were sold?", 3).down_depth == 0
    assert classify_query_traversal("What is the parameter?", 3).down_depth == 1
    assert classify_query_traversal("Compare the cause and effect", 3).down_depth == 2


def test_all_prompt_layers_have_ids_and_provenance():
    metadata = {"source_id": "S1", "source_file": "textbook.txt"}
    node = AbstractNode(7, "river summary", [2], metadata=metadata)
    abstract = _format_abstract(node)
    with patch.dict(os.environ, {"BRIDGE_STRICT_PROVENANCE": "1", "BRIDGE_ANSWER_FORMAT": "short-reference-v1"}):
        prompt = build_layered_bridge_prompt("which bank?", [{**metadata, "chunk_id": "2", "bridge_leaf_id": "7", "content": "river bank"}], [abstract], [abstract])
    assert prompt.count("file: textbook.txt") == 3
    assert "Chunk ID: C2" in prompt and "Abstract ID: A7" in prompt and "source ID: S1" in prompt
    assert "**Answer:**" in prompt
