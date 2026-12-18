"""Check the online timer includes encoding, retrieval and prompt assembly."""
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import patch


def test_bridge_timer_covers_all_three_stages():
    import numpy as np
    from rag_base import rag_complete as rag

    clock = [0.0]

    def encode(*args, **kwargs):
        clock[0] += 3
        return np.asarray([[1.0, 0.0]])

    def retrieve(**kwargs):
        clock[0] += 5
        return SimpleNamespace(entities=[], chunks=[], global_abstracts=[], relational_abstracts=[])

    def prompt(*args):
        clock[0] += 7
        return "complete prompt"

    db = SimpleNamespace(get_all_keys=lambda: ["timer_test"])
    with patch.object(rag, "get_embed_model", return_value=SimpleNamespace(encode=encode)), \
         patch.object(rag, "retrieve_bridge_context", side_effect=retrieve), \
         patch.object(rag, "build_layered_bridge_prompt", side_effect=prompt), \
         patch.object(rag.time, "perf_counter", side_effect=lambda: clock[0]), \
         contextlib.redirect_stdout(io.StringIO()):
        result = rag.augment_prompt("question", db, forest=[], search_method=7)
    assert result == "complete prompt"
    assert rag.get_retrieval_time() == 15.0
