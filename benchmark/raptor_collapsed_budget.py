"""RAPTOR collapsed-tree retrieval with a 2,000-token evidence budget."""
import numpy as np

from benchmark.same_api_common import Evidence
from benchmark.same_api_raptor import RaptorRetriever

BUDGET = 2000
VERSION = "raptor-collapsed-2000-v1"


def prefix_within_budget(ranked, encoding, limit=BUDGET):
    """Stop before the first over-budget node, including context separators."""
    chosen = []
    parts = []
    token_count = 0
    node_token_count = 0
    for position, score, raw_text in ranked:
        node_tokens = len(encoding.encode(raw_text, disallowed_special=()))
        text = " ".join(raw_text.splitlines())
        candidate = "\n\n".join([*parts, text])
        size = len(encoding.encode(candidate, disallowed_special=()))
        if node_token_count + node_tokens > limit or size > limit:
            return chosen, "\n\n".join(parts), token_count, float(score)
        node_token_count += node_tokens
        token_count = size
        parts.append(text)
        chosen.append((position, score))
    return chosen, "\n\n".join(parts), token_count, None


class CollapsedBudgetRaptor(RaptorRetriever):
    method = "raptor_collapsed_2000"

    def __init__(self, corpus, directory, encoding):
        super().__init__(corpus, directory)
        self.encoding = encoding

    def _text(self, node):
        if node["raw_id"] is None:
            return node["text"]
        text = self.corpus.chunks[node["raw_id"]]
        if "source_span" in node:
            start, end = node["source_span"]
            text = text[start:end]
        return text

    def _ranked_prefix(self, vector, data, *, whole_index=False):
        total = len(data["nodes"])
        width = total if whole_index else min(64, total)
        query = np.asarray([vector], dtype=np.float32)
        while True:
            scores, ids = data["index"].search(query, width)
            scores, ids = scores[0], ids[0]
            order = np.lexsort((ids, -scores))
            ranked = ((int(ids[i]), float(scores[i]), self._text(data["nodes"][ids[i]])) for i in order)
            chosen, context, tokens, stopper = prefix_within_budget(ranked, self.encoding)
            # Include all equal-scoring nodes at the cutoff before resolving
            # ties by ID. Grow only when the budget decision needs more ranks.
            if width == total or (stopper is not None and stopper > float(scores[-1])):
                return chosen, context, tokens, stopper
            width = min(width * 2, total)

    def retrieve(self, query, vector, scope, *, whole_index=False):
        data = self.scopes[scope]
        chosen, text, tokens, stopper = self._ranked_prefix(vector, data, whole_index=whole_index)
        evidence = Evidence(sections={"Retrieved Evidence": [text] if text else []})
        nodes = []
        for position, similarity in chosen:
            node = data["nodes"][position]
            cid = node["raw_id"] if node["raw_id"] is not None else node["chunk_ids"][0]
            meta = self.corpus.metadata[cid]
            source = {**meta, "similarity": similarity}
            if scope and source["subfolder_path"] != scope:
                raise RuntimeError("RAPTOR node escaped its source scope")
            if node["raw_id"] is None:
                source.update(abstract_id=node["node_id"], covered_chunk_ids=node["chunk_ids"])
            else:
                source["chunk_id"] = cid
                if "source_span" in node:
                    source["source_span"] = node["source_span"]
            evidence.sources.append(source)
            nodes.append({"id": node["node_id"], "level": node["level"]})
        evidence.diagnostics = {
            "method": self.method,
            "policy": VERSION,
            "selected": nodes,
            "searched_nodes": len(data["nodes"]),
            "retrieved_tokens": tokens,
            "budget_stop": stopper is not None,
        }
        return evidence
