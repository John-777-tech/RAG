from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from benchmark.same_api_common import BudgetedPromptBuilder, Corpus, DenseRetriever, Evidence, PromptBuilder, SharedAPI, measured_query
from benchmark.same_api_graph import spanning_edges, validate_relations, parse_relations
from benchmark.zip_entity_retrievers import ZipEntityScope, graph_neighbors_for_files
from grag_graph.node import EntityNode


def test_dense_search_is_scoped_before_topk():
    corpus = Corpus.__new__(Corpus)
    corpus.name = "aalcr"
    corpus.vectors = np.array([[.6, .8], [.8, .6], [1., 0.]], dtype=np.float32)
    corpus.metadata = [{"subfolder_path": "scope/a", "source_id": "Sa", "source_file": "scope/a/a.txt"},
                       {"subfolder_path": "scope/a", "source_id": "Sa", "source_file": "scope/a/a.txt"},
                       {"subfolder_path": "scope/b", "source_id": "Sb", "source_file": "scope/b/b.txt"}]
    corpus.chunks = ["a0", "a1", "b"]
    corpus.scopes = {"scope/a": np.array([0, 1]), "scope/b": np.array([2])}
    corpus._flat = {};corpus.warm_dense()
    evidence = DenseRetriever(corpus).retrieve("query", np.array([1.,0.], dtype=np.float32), "scope/a")
    assert [r["chunk_id"] for r in evidence.sources] == [1, 0]
    assert all(r["source_id"] == "Sa" for r in evidence.sources)


def test_dense_search_limits_the_files_within_a_document_set():
    corpus = Corpus.__new__(Corpus)
    corpus.name = "aalcr"
    corpus.vectors = np.array([[.8, .6], [1., 0.]], dtype=np.float32)
    corpus.metadata = [
        {"subfolder_path": "scope/a", "source_file": "scope/a/e\u0301.txt"},
        {"subfolder_path": "scope/a", "source_file": "scope/a/unlisted.txt"},
    ]
    corpus.scopes = {"scope/a": np.array([0, 1])}
    corpus._flat = {}
    corpus.warm_dense()
    query = np.array([1., 0.], dtype=np.float32)

    assert corpus.dense_ids(query, "scope/a", k=1)[0][0] == 1
    assert corpus.dense_ids(query, "scope/a", k=1, source_files={"scope/a/é.txt"})[0][0] == 0


def test_graph_filters_neighbors_before_reranking_a_global_anchor():
    anchor = EntityNode("shared anchor")
    anchor.add_neighbor(EntityNode("supported relation"))
    anchor.add_neighbor(EntityNode("outside relation"))
    index = ZipEntityScope.__new__(ZipEntityScope)
    index.seed = 42
    index.graph = SimpleNamespace(find_nearest=lambda name: [anchor])
    index.nlp = lambda query: SimpleNamespace(ents=[SimpleNamespace(text=query, label_="EXTRA")])
    by_file = {
        "scope/a/allowed.txt": {"shared anchor": {"supported relation"}},
        "scope/b/other.txt": {"shared anchor": {"outside relation"}},
    }
    allowed_neighbors = graph_neighbors_for_files(by_file, {"scope/a/allowed.txt"})

    def rank(query, candidates, k):
        assert "outside relation" not in " ".join(candidates)
        return candidates[:k]

    contexts, _ = index.contexts("shared anchor", "graph_entity", rank,
                                 allowed_graph_neighbors=allowed_neighbors)
    assert len(contexts) == 1 and "supported relation" in contexts[0]
    no_support, _ = index.contexts("shared anchor", "graph_entity", rank, allowed_graph_neighbors={})
    assert no_support == []
    assert "outside relation" in anchor.get_context()


def test_tree_removes_cycles_while_graph_keeps_source_edges():
    names = ["a", "b", "c", "d"]
    edges = [(0, 1), (1, 2), (2, 0)]
    tree = spanning_edges(names, edges)
    assert len(tree) == 2 and set(tree).issubset(range(3))
    # Tree is a real source-edge subset, while Graph retains all three edges.
    assert len(edges) > len(tree)


def test_relation_support_rejects_wrong_sources_and_hallucinated_names():
    corpus = SimpleNamespace(chunks=["BRCA1 causes a higher risk of breast cancer."])
    good = {"subject": "BRCA1", "relation": "increases_risk", "object": "breast cancer", "chunk_id": 0,
            "evidence_quote": "BRCA1 causes a higher risk of breast cancer."}
    rows = [good, dict(good, subject="BRCA2"), dict(good, chunk_id=9), dict(good, evidence_quote="invented evidence")]
    accepted, rejected = validate_relations(rows, corpus, {0})
    assert len(accepted) == 1 and rejected == 3
    assert parse_relations('{"relations":[]}') == []
    with pytest.raises(ValueError): parse_relations('{"other":[]}')


def test_complete_timing_includes_embedding_search_and_prompt():
    now = [0.]
    def embedding(texts, **kwargs):
        now[0] += .01
        return np.array([[1., 0.]])
    def retrieve(*args):
        now[0] += .02
        return Evidence(sources=[{"subfolder_path": "", "source_file": "book.txt"}])
    def build(q, ev):
        now[0] += .03
        return q, 5
    def answer(prompt):
        assert "GOLD_MUST_NOT_BE_SENT" not in prompt
        now[0] += .04
        return {"text": "**Answer:** response", "max_tokens":8192, "usage":None}
    with patch("benchmark.same_api_common.time.perf_counter", lambda: now[0]), patch("benchmark.same_api_common.get_model", return_value=SimpleNamespace(encode=embedding)):
        row = measured_query({"question":"question", "answer":"GOLD_MUST_NOT_BE_SENT"}, SimpleNamespace(name="medqa"),
            SimpleNamespace(retrieve=retrieve, method="test"), SimpleNamespace(answer=answer, model="same-model"), SimpleNamespace(build=build))
    assert row["retrieval_time"] == pytest.approx(.06)
    assert row["generation_time"] == pytest.approx(.04)
    assert row["time"] == pytest.approx(.10)
    assert row["retrieval_time"] == pytest.approx(sum(row[k] for k in ["query_embedding_time","index_search_time","context_assembly_time"]))


def test_raptor_degenerate_budget_guard_keeps_all_children():
    from benchmark.same_api_raptor import token_bounded_clusters
    class Encoding:
        def encode(self, text, **kwargs): return text.split()
    nodes = [{"id":i,"text": ("word "*1900)+str(i),"vector":[1.,0.]} for i in range(3)]
    stats = {"nonprogress_semantic_bisections":0,"degenerate_token_packing":0}
    with patch("benchmark.same_api_raptor.two_stage_clusters", lambda values:[list(range(len(values)))]):
        clusters = token_bounded_clusters(nodes, Encoding(), stats)
    assert sorted(i for group in clusters for i in group) == [0,1,2]
    assert stats["degenerate_token_packing"] == 1


def test_source_windows_preserve_every_character_and_budget():
    from benchmark.source_windows import source_windows
    class Encoding:
        def encode(self, text, **kwargs): return list(text)
    text = "Clinical αβ 中文🙂 evidence. " * 100
    windows = source_windows(text, Encoding(), max_tokens=120, overlap_chars=10)
    covered = set()
    for start, end, value in windows:
        assert value == text[start:end] and len(value) <= 120
        covered.update(range(start, end))
    assert covered == set(range(len(text)))
    assert windows[0][0] == 0 and windows[-1][1] == len(text)


def test_relation_windows_keep_chunk_ids_and_file_boundaries():
    from benchmark.source_windows import relation_source_groups
    class Encoding:
        def encode(self, text, **kwargs): return list(text)
    corpus = SimpleNamespace(chunks=["a" * 8000, "b" * 8000], files={"a":[0], "b":[1]})
    groups = relation_source_groups(corpus, Encoding())
    assert {unit[0] for group in groups for unit in group} == {0, 1}
    for group in groups:
        assert len({unit[0] for unit in group}) == 1
        assert sum(len(unit[3]) for unit in group) <= 6000
        assert all(unit[3] == corpus.chunks[unit[0]][unit[1]:unit[2]] for unit in group)


def test_raptor_oversized_leaves_retain_original_chunk_and_span():
    from benchmark.same_api_raptor import prepared_raptor_nodes
    class Encoding:
        def encode(self, text, **kwargs): return list(text)
    corpus = SimpleNamespace(chunks=["x" * 8000, "short"], vectors=np.array([[1.,0.],[0.,1.]]))
    model = SimpleNamespace(encode=lambda texts, **kwargs:np.array([[.6,.8] for _ in texts]))
    with patch("benchmark.same_api_raptor.get_model",return_value=model):
        nodes = prepared_raptor_nodes(corpus,[0,1],Encoding())
    long = [n for n in nodes if n['raw_id']==0]
    assert len(long)>1 and all(len(n['text'])<=3000 for n in long)
    assert {i for n in long for i in range(*n['source_span'])} == set(range(8000))
    assert all(n['text']==corpus.chunks[0][slice(*n['source_span'])] for n in long)
    assert nodes[-1]['raw_id']==1 and 'source_span' not in nodes[-1]
def test_factual_reserve_preserves_each_passage_when_relations_fill_budget():
    builder = PromptBuilder(max_context_tokens=100)
    evidence = Evidence()
    evidence.sections["Logical Relations and Abstracts"] = [" relationship" * 100]
    evidence.sections["Factual Evidence"] = [
        "[Chunk ID: C1]\n" + " first" * 100,
        "[Chunk ID: C2]\nshort fact",
        "[Chunk ID: C3]\n" + " third" * 100,
    ]
    legacy, legacy_tokens = builder.build("Question?", evidence)
    reserved, tokens = builder.build("Question?", evidence, factual_reserve=60)
    assert legacy_tokens == tokens == 100
    assert "[Factual Evidence]\n(none)" in legacy
    assert "[Chunk ID: C1]\n first" in reserved
    assert "[Chunk ID: C2]\nshort fact" in reserved
    assert "[Chunk ID: C3]\n third" in reserved


def test_factual_reserve_keeps_complete_evidence_when_it_fits():
    builder = PromptBuilder(max_context_tokens=100)
    evidence = Evidence()
    evidence.sections["Logical Relations and Abstracts"] = ["One relevant relation."]
    evidence.sections["Factual Evidence"] = ["[Chunk ID: C1]\nOriginal text."]
    assert builder.build("Question?", evidence) == builder.build("Question?", evidence, factual_reserve=60)


def test_bridge_prompt_gives_original_passages_priority_over_both_summary_layers():
    evidence = Evidence()
    evidence.sections["Global Background"] = [" global" * 120]
    evidence.sections["Logical Relations and Abstracts"] = [" relation" * 60]
    blocks = [f"[Chunk ID: C{i}]\n" + f" fact{i}" * 10 for i in range(3)]
    evidence.sections["Factual Evidence"] = blocks
    legacy = PromptBuilder(max_context_tokens=120)
    bridge = BudgetedPromptBuilder(max_context_tokens=120)

    assert "[Factual Evidence]\n(none)" in legacy.build("Question?", evidence)[0]
    prompt, tokens = bridge.build("Question?", evidence)
    assert all(block in prompt for block in blocks)
    context = prompt.split("\n\n", 1)[1].rsplit("\n\n[Question]\n", 1)[0]
    assert tokens == len(bridge.encoding.encode(context)) <= 120

    evidence.sections["Global Background"] = ["Brief background."]
    evidence.sections["Logical Relations and Abstracts"] = ["Brief relation."]
    assert bridge.build("Question?", evidence)[0] == legacy.build("Question?", evidence)[0]


def test_answer_retries_length_but_rejects_filtered_partial_text(tmp_path):
    api = SharedAPI.__new__(SharedAPI)
    api.model, api.base, api.cache = "test-model", "https://example.com", tmp_path
    calls = []
    finishes = iter(("length", "stop", "content_filter"))

    def create(**kwargs):
        calls.append(kwargs["max_tokens"])
        choice = SimpleNamespace(finish_reason=next(finishes),
                                 message=SimpleNamespace(content="partial or complete text"))
        return SimpleNamespace(choices=[choice], usage=None, model=api.model)

    api.client = lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch("rag_base.api_budget.summary_request", lambda request: request()):
        assert api.answer("Question?")["finish_reason"] == "stop"
        assert calls == [8192, 16384]
        with pytest.raises(RuntimeError, match="content_filter"):
            api.answer("Question?")


