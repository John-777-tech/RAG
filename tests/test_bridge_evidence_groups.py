from types import SimpleNamespace

import numpy as np
import tiktoken

from rag_base.bridge_coverage import CoverageConfig
from rag_base.bridge_evidence_groups import CoherentBridge, render_answer


def context(chunks, files, ids, *, budget=180, examples=False):
    corpus = SimpleNamespace(chunks=chunks, metadata=[{"source_file": file} for file in files])
    encoding = tiktoken.get_encoding("cl100k_base")
    bridge = CoherentBridge(corpus, None, encoding, CoverageConfig(max_context_tokens=budget))
    vectors = np.eye(len(ids))
    pool = SimpleNamespace(ids=ids, vectors=vectors, relevance=vectors[0], support=vectors[:, [0]])
    return bridge.select_context("Which period?", (vectors[0],), pool, examples=examples)


def test_only_consecutive_in_pool_neighbours_from_one_file_are_grouped():
    chunks = ["anchor", "continuation", "other file", "unavailable", "later"]
    text, _, ids = context(chunks, ["one", "one", "two", "two", "two"], [0, 1, 2, 4])
    assert ids[:2] == [0, 1] and 3 not in ids
    assert "[Chunk C1 | one]" in text.split("\n\n---\n\n")[0]
    assert "[Chunk C2 | two]" not in text.split("\n\n---\n\n")[0]


def test_an_oversized_neighbour_cannot_displace_its_anchor():
    text, used, ids = context(["answer passage", "long passage " * 300], ["doc", "doc"], [0, 1], budget=60)
    assert ids == [0] and "answer passage" in text
    assert 0 < used <= 60


def test_examples_remain_complete_and_question_round_trips_for_either_evidence_role():
    chunks = [f"Training input:\nsample {i}\nTraining reference:\nsubject {i}" for i in range(5)]
    text, _, ids = context(chunks, list("abcde"), list(range(5)), examples=True)
    assert len(ids) == 3 and all(chunks[i] in text for i in ids)
    for task in ("aalcr", "medqa", "aeslc", "dart"):
        prompt = render_answer(task, text, "The target")
        assert text in prompt and prompt.endswith("The target") and "**Answer:**" in prompt
