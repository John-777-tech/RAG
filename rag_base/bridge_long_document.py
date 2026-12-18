"""Budgeted multi-document evidence selection with adaptive Bridge candidates."""

from collections import Counter
from dataclasses import dataclass
import re
from unicodedata import normalize

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


VERSION = "bridge-long-document-v1"
MAX_CONTEXT_TOKENS = 2800
BRIDGE_CHUNKS = 24
RAW_PASSAGES = 24
ABSTRACTS = 5
NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?![\w.])")


@dataclass(frozen=True)
class Passage:
    label: str
    text: str
    file: str
    source_id: str
    scope: str
    chunk_ids: tuple[int, ...]
    abstract_id: int | None = None


class LongDocumentBridge:
    """Search the allowlisted original passages and Bridge's own summary nodes."""

    def __init__(self, corpus, engine, encoding, scopes):
        from rag_base.bridge_retrieval import _forest_node_maps, _node_embedding, get_bridge_record_cache

        self.engine, self.encoding = engine, encoding
        self.passages = [
            Passage(f"C{cid}", text, normalize("NFC", meta["source_file"]), meta["source_id"],
                    meta["subfolder_path"], (cid,))
            for cid, (text, meta) in enumerate(zip(corpus.chunks, corpus.metadata, strict=True))
        ]
        self.raw_count = len(self.passages)
        self.node_positions = {}
        adapter = engine.adapter
        records = get_bridge_record_cache(adapter.db, adapter.table)
        nodes, _ = _forest_node_maps(adapter.forest)
        node_vectors = []
        for node_id, node in sorted(nodes.items()):
            ids = tuple(sorted(int(cid) for cid in node.get_chunk_ids()))
            if not ids:
                continue
            origin = self.passages[ids[0]]
            if any(self.passages[cid].file != origin.file for cid in ids):
                continue
            content = node.get_content().strip()
            v = np.asarray(_node_embedding(node, records, adapter.model), dtype=np.float32)
            if not content or not v.size or not np.linalg.norm(v):
                continue
            self.node_positions[node_id] = len(self.passages)
            self.passages.append(Passage(f"A{node_id}", content, origin.file, origin.source_id, origin.scope, ids, node_id))
            node_vectors.append(v / np.linalg.norm(v))
        self.vectors = np.vstack((corpus.vectors, np.asarray(node_vectors, dtype=np.float32)))
        if not np.isfinite(self.vectors).all():
            raise RuntimeError("Source index contains invalid vectors")
        self.lexical = TfidfVectorizer(dtype=np.float32, ngram_range=(1, 2), min_df=2,
                                       sublinear_tf=True, stop_words="english")
        self.term_matrix = self.lexical.fit_transform(p.text for p in self.passages)
        self.numbers = [frozenset(NUMBER.findall(p.text)) for p in self.passages]
        self.scope_rows = {}
        for scope, files in set(scopes):
            selected = np.asarray([j for j, p in enumerate(self.passages)
                                   if p.scope == scope and (files is None or p.file in files)], dtype=np.int64)
            if not selected.size:
                raise RuntimeError(f"Missing allowed evidence for document set {scope}")
            self.scope_rows[(scope, files)] = selected

    def retrieve(self, query, vector, scope, files):
        evidence = self.engine.retrieve(query, vector, scope, source_files=files, k=BRIDGE_CHUNKS,
                                        include_abstracts=False)
        adaptive_raw = {int(row["chunk_id"]) for row in evidence.sources}
        adaptive_nodes = {self.node_positions[node] for node in evidence.diagnostics["visited_abstract_ids"]
                          if node in self.node_positions}
        adaptive = adaptive_raw | adaptive_nodes
        ids = self.scope_rows[(scope, files)]
        similarity = np.einsum("ij,j->i", self.vectors[ids], np.asarray(vector, dtype=np.float32))
        if not np.isfinite(similarity).all() or (np.abs(similarity) > 1.001).any():
            raise RuntimeError("Invalid cosine similarities")
        query_terms = self.lexical.transform([query])
        keyword = (self.term_matrix[ids] @ query_terms.T).toarray().ravel()
        if keyword.max() > 0:
            keyword = keyword / keyword.max()
        numbers = frozenset(NUMBER.findall(query))
        exact_number = np.array([len(numbers & self.numbers[i]) / max(1, len(numbers)) for i in ids], dtype=np.float32)
        routed = np.array([int(i) in adaptive for i in ids], dtype=np.float32)
        rank = 0.78 * similarity + 0.22 * keyword + 0.07 * exact_number + 0.042 * routed
        order = np.lexsort((ids, -rank))
        raw = np.asarray([j for j in order if ids[j] < self.raw_count][:96])
        abstracts = np.asarray([j for j in order if ids[j] >= self.raw_count][:24])
        shortlist = np.asarray([*raw, *abstracts], dtype=np.int64)
        return ids[shortlist], rank[shortlist], evidence.diagnostics | {
            "bridge_raw_candidates": sorted(adaptive_raw),
            "bridge_summary_candidates": sorted(self.passages[j].abstract_id for j in adaptive_nodes),
            "scope_candidate_count": int(ids.size),
        }

    def select(self, ids, scores):
        matrix = self.vectors[ids]
        remaining = np.asarray(scores, dtype=np.float64).copy()
        repeated = np.zeros(len(ids), dtype=np.float64)
        file_counts = Counter()
        content = set()
        selected, blocks, sources = [], [], []
        context_tokens, used_abstracts, used_raw = 0, 0, 0
        abstract_tokens = 0
        while np.isfinite(remaining).any() and len(selected) < RAW_PASSAGES + ABSTRACTS:
            penalties = np.asarray([max(0, file_counts[self.passages[j].file] - 2) * .014 for j in ids])
            local = int(np.argmax(remaining - repeated - penalties))
            if not np.isfinite(remaining[local]):
                break
            cid = int(ids[local])
            p = self.passages[cid]
            remaining[local] = -np.inf
            is_summary = p.abstract_id is not None
            if p.text in content or (is_summary and used_abstracts >= ABSTRACTS) or (not is_summary and used_raw >= RAW_PASSAGES):
                continue
            title = p.file.rsplit("/", 1)[-1]
            block = f"[{p.label} | {title}]\n{p.text}"
            cost = len(self.encoding.encode(("\n\n" if blocks else "") + block, disallowed_special=()))
            if context_tokens + cost > MAX_CONTEXT_TOKENS or (is_summary and abstract_tokens + cost > 660):
                continue
            selected.append(cid)
            blocks.append(block)
            context_tokens += cost
            file_counts[p.file] += 1
            content.add(p.text)
            if is_summary:
                used_abstracts += 1
                abstract_tokens += cost
                sources.append({"abstract_id": p.abstract_id, "covered_chunk_ids": list(p.chunk_ids),
                                "source_file": p.file, "source_id": p.source_id})
            else:
                used_raw += 1
                sources.append({"chunk_id": p.chunk_ids[0], "source_file": p.file, "source_id": p.source_id})
            similarity = np.einsum("ij,j->i", matrix, matrix[local])
            repeated = np.maximum(repeated, 0.14 * np.maximum(0, similarity - 0.49))
        if not blocks:
            raise RuntimeError("No usable evidence within the source budget")
        evidence = "\n\n".join(blocks)
        context_tokens = len(self.encoding.encode(evidence, disallowed_special=()))
        assert context_tokens <= MAX_CONTEXT_TOKENS
        return evidence, context_tokens, sources, {"selected_raw": used_raw, "selected_summaries": used_abstracts}

    @staticmethod
    def prompt(query, evidence, *, direct=False):
        instruction = (
            "Answer the question using the supplied source passages. Read across documents and periods when "
            "the question asks for a comparison, count, or timeline. Match each figure to its unit, company, "
            "period and table label before drawing a conclusion. Use original names, dates and amounts, "
            "apply the question's requested operations and ordering, and include every requested part. "
            "Briefly indicate any part not established by the evidence. Give a concise, direct answer on a "
            "single line beginning with **Answer:**. Omit source IDs in the answer."
        )
        if direct:
            instruction = (
                "Answer in the language of the question using the supplied source passages. Compare documents, "
                "check dates and units, and compute any needed values silently. Output exactly one line that begins "
                "with **Answer:** and contains only the requested answer. For a name, title, date, count or amount, "
                "give only that name, title, date, count or amount. Include units when necessary. For a list or "
                "ranking, give only the requested items and their requested attributes in the requested order. "
                "Provide reasoning only if the question explicitly asks for it. If no requested part can be supported "
                "by the evidence, return **Answer:** Insufficient information."
            )
        return instruction + "\n\n[Retrieved Evidence]\n" + evidence + "\n\n[Question]\n" + query
