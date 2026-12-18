"""Shared source corpus, API settings and timing for the isolated 100-Q study."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "work/same_api_100"
VERSION = "same-api-100-v1"
PROTOCOL_REVISION = "source-windows-2"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{threading.get_ident()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def normalize(value):
    return " ".join(str(value).casefold().split())


def allowed(metadata, scope):
    return not scope or metadata["subfolder_path"] == scope


def aalcr_source_files(item):
    filenames = item.get("data_source_filenames")
    if not filenames:
        return None
    if isinstance(filenames, str):
        filenames = filenames.split(";")
    scope = f"{item['document_category']}/{item['document_set_id']}"
    return frozenset(unicodedata.normalize("NFC", f"{scope}/{name.strip()}")
                     for name in filenames if name.strip())


@dataclass
class Evidence:
    sections: dict = field(default_factory=lambda: {"Global Background": [], "Logical Relations and Abstracts": [], "Factual Evidence": []})
    sources: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


class Corpus:
    def __init__(self, name, *, smoke=False, smoke_scopes=None):
        from rag_base.build_index import collect_chunks
        from rag_base.semantic_index import _source_metadata, file_hash
        self.name = name
        self.source = ROOT / ("extracted_data/lcr_chunks.txt" if name == "aalcr" else "extracted_data/medqa_textbook/medqa_chunks.txt")
        self.chunks = collect_chunks(str(self.source))
        self.metadata = _source_metadata(self.source, self.chunks)
        candidates = sorted((ROOT / "work/v4_build").glob(f"{name}_full_*/raw_vectors.npy"))
        candidates = [p for p in candidates if p.parent.name.endswith("bridge-rag-v4-entity-context")]
        if len(candidates) != 1:
            raise RuntimeError("Expected one complete v4 raw-vector reuse source")
        self.v4_work = candidates[0].parent
        manifest = read_json(ROOT / "vec_db_cache" / (self.v4_work.name + ".db") / "semantic_manifest.json")
        if not manifest["complete"] or manifest["identity"]["source_hash"] != file_hash(self.source) or manifest["identity"]["encoder"] != ENCODER or manifest["identity"]["source_metadata_hash"] != file_hash(self.source.with_name(self.source.stem + "_metadata.json")):
            raise RuntimeError("Raw-vector reuse corpus/encoder mismatch")
        self.vectors = np.load(candidates[0], mmap_mode="r")
        if len(self.vectors) != len(self.chunks):
            raise RuntimeError("Raw-vector count mismatch")
        self.scopes = {"": np.arange(len(self.chunks), dtype=np.int64)}
        self.files = {}
        for i, meta in enumerate(self.metadata):
            self.files.setdefault(meta["source_file"], []).append(i)
        if name == "aalcr":
            scopes = {}
            for i, meta in enumerate(self.metadata):
                scopes.setdefault(meta["subfolder_path"], []).append(i)
            self.scopes.update({s: np.asarray(ids, dtype=np.int64) for s, ids in scopes.items()})
        self.smoke = smoke
        if smoke:
            # Functional fixtures only; formal runs always use the entire source.
            if name == "aalcr" and smoke_scopes:
                selected = [values for scope in dict.fromkeys(smoke_scopes) for values in [v for v in self.files.values() if self.metadata[v[0]]["subfolder_path"] == scope][:2]]
            else:
                selected = list(self.files.values())[:2]
            ids = {i for values in selected for i in values[:20]}
            self.files = {k: [i for i in values if i in ids] for k, values in self.files.items() if any(i in ids for i in values)}
            self.scopes = {s: np.asarray([i for i in values if i in ids], dtype=np.int64) for s, values in self.scopes.items()}
        self.identity = {"version": VERSION, "dataset": name, "source_sha256": file_hash(self.source), "encoder": ENCODER,
                         "source_metadata_sha256": file_hash(self.source.with_name(self.source.stem + "_metadata.json")), "smoke": smoke}
        if smoke:
            self.identity["smoke_chunk_ids"] = sorted(ids)
        self.directory = RUN / "indexes" / (name + ("_smoke" if smoke else ""))
        self.directory.mkdir(parents=True, exist_ok=True)
        self._flat = {}

    def warm_dense(self):
        import faiss
        faiss.omp_set_num_threads(1)
        for scope, ids in self.scopes.items():
            if self.name == "aalcr" and scope == "":
                continue
            index = faiss.IndexFlatIP(self.vectors.shape[1])
            index.add(np.ascontiguousarray(self.vectors[ids], dtype=np.float32))
            self._flat[scope] = index

    def dense_ids(self, vector, scope, k=3, *, source_files=None):
        if scope not in self._flat:
            raise RuntimeError("Scope index was not prepared before query timing")
        ids = self.scopes[scope]
        if source_files is not None:
            permitted = [i for i in ids
                         if unicodedata.normalize("NFC", self.metadata[i]["source_file"]) in source_files]
            if len(permitted) < len(ids):
                return self.rank_subset(vector, permitted, scope, k)
        scores, local = self._flat[scope].search(np.asarray([vector], dtype=np.float32), min(k, len(ids)))
        return [(int(ids[i]), float(s)) for s, i in zip(scores[0], local[0]) if i >= 0]

    def rank_subset(self, vector, ids, scope, k=3):
        ids = np.asarray(sorted({int(i) for i in ids if allowed(self.metadata[int(i)], scope)}), dtype=np.int64)
        if len(ids) == 0:
            return []
        scores = np.asarray(self.vectors[ids]) @ np.asarray(vector, dtype=np.float32)
        order = np.lexsort((ids, -scores))[:k]
        return [(int(ids[j]), float(scores[j])) for j in order]

    def raw_evidence(self, ranked):
        evidence = Evidence()
        for i, score in ranked:
            meta = self.metadata[i]
            evidence.sections["Factual Evidence"].append(f"[Chunk ID: C{i} | source ID: {meta['source_id']} | file: {meta['source_file']}]\n{self.chunks[i]}")
            evidence.sources.append({"chunk_id": i, **meta, "similarity": score})
        return evidence


class DenseRetriever:
    method = "naive"
    def __init__(self, corpus):
        self.corpus = corpus

    def retrieve(self, query, vector, scope):
        evidence = self.corpus.raw_evidence(self.corpus.dense_ids(vector, scope))
        evidence.diagnostics = {"method": self.method, "search": "FAISS IndexFlatIP exact cosine", "searched_chunks": len(self.corpus.scopes[scope])}
        return evidence


class PromptBuilder:
    def __init__(self, max_context_tokens=8000):
        import tiktoken
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.max_context_tokens = max_context_tokens

    def build(self, query, evidence, *, factual_reserve=0):
        context, used = self._pack(evidence, self.max_context_tokens, factual_reserve)
        return self._render(query, context), used

    def _pack(self, evidence, budget, factual_reserve):
        factual_label = "Factual Evidence"
        factual_tokens = []
        if factual_reserve:
            factual_tokens = [self.encoding.encode(block, disallowed_special=())
                              for block in evidence.sections.get(factual_label, ())]
        reserved = min(factual_reserve, budget, sum(map(len, factual_tokens)))
        parts, used = [], 0
        for label, blocks in evidence.sections.items():
            accepted = []
            if label == factual_label and reserved:
                limits = self._share_budget(factual_tokens, budget - used)
                accepted = [self.encoding.decode(tokens[:limit])
                            for tokens, limit in zip(factual_tokens, limits) if limit]
                used += sum(limits)
                reserved = 0
            else:
                for block in blocks:
                    tokens = self.encoding.encode(block, disallowed_special=())
                    remaining = budget - used - reserved
                    if remaining <= 0:
                        break
                    accepted.append(self.encoding.decode(tokens[:remaining]))
                    used += min(len(tokens), remaining)
            parts.append(f"[{label}]\n" + ("\n---\n".join(accepted) or "(none)"))
        return "\n\n".join(parts), used

    @staticmethod
    def _render(query, context):
        return ("Answer the question in its language using the retrieved information. "
                "If the information is insufficient, say so briefly. "
                "Return exactly one line: **Answer:** followed by the concise final answer. "
                "For multiple-choice questions give the selected option text, without option letters, explanations or source IDs.\n\n"
                + context + "\n\n[Question]\n" + query)

    @staticmethod
    def _share_budget(blocks, budget):
        """Give each evidence block a share and redistribute what short blocks leave."""
        limits = [0] * len(blocks)
        ordered = sorted(range(len(blocks)), key=lambda i: len(blocks[i]))
        for position, i in enumerate(ordered):
            remaining_blocks = len(ordered) - position
            limit = min(len(blocks[i]), (budget + remaining_blocks - 1) // remaining_blocks)
            limits[i] = limit
            budget -= limit
        return limits


class BudgetedPromptBuilder(PromptBuilder):
    """Reserve space for passages and count the actual serialized context."""

    def build(self, query, evidence):
        budget = self.max_context_tokens
        while budget >= 0:
            context, _ = self._pack(evidence, budget, factual_reserve=budget)
            count = len(self.encoding.encode(context, disallowed_special=()))
            if count <= self.max_context_tokens:
                return self._render(query, context), count
            budget -= count - self.max_context_tokens
        raise ValueError("Context budget cannot hold its section headings")


class SharedAPI:
    """All methods use identical endpoint/model/temperature/answer budgets."""
    def __init__(self):
        self.local = threading.local()
        self.model = os.environ["MODEL_NAME"]
        self.base = os.environ["BASE_URL"]
        self.cache = RUN / "api_cache"
        self.cache.mkdir(parents=True, exist_ok=True)

    def client(self):
        if not hasattr(self.local, "client"):
            from openai import OpenAI
            self.local.client = OpenAI(api_key=os.getenv("ARK_API_KEY") or os.environ["OPENAI_API_KEY"], base_url=self.base, timeout=90, max_retries=0)
        return self.local.client

    def call(self, prompt, *, kind, max_tokens, thinking, validator=None, cache=True):
        from rag_base.api_budget import summary_request
        identity = {"version": VERSION, "model": self.model, "base": self.base, "prompt": prompt,
                    "kind": kind, "max_tokens": max_tokens, "thinking": thinking, "temperature": 0}
        path = self.cache / (sha(json.dumps(identity, sort_keys=True)) + ".json")
        if cache and path.is_file():
            stored = read_json(path)
            if validator:
                validator(stored["text"])
            return stored
        kwargs = {"extra_body": {"thinking": {"type": "disabled"}}} if thinking == "disabled" else {}
        for repair in range(3):
            current = prompt if repair == 0 else prompt + "\nReturn syntactically valid JSON only, with no Markdown fences."
            response = summary_request(lambda: self.client().chat.completions.create(
                model=self.model, temperature=0, max_tokens=max_tokens,
                messages=[{"role": "system", "content": "You are a helpful assistant. You should use the same language as the user."},
                          {"role": "user", "content": current}], **kwargs))
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise RuntimeError("Answer exceeded token limit" if kind == "answer" else f"{kind} exceeded token limit")
            if kind == "answer" and choice.finish_reason != "stop":
                raise RuntimeError(f"Incomplete answer (finish_reason={choice.finish_reason})")
            text = (choice.message.content or "").strip()
            if not text:
                raise RuntimeError("Empty API response")
            try:
                if validator:
                    validator(text)
            except (ValueError, KeyError, TypeError):
                if repair == 2:
                    raise
                continue
            result = {"text": text, "response_model": response.model, "usage": response.usage.model_dump() if response.usage else None,
                      "request_model": self.model, "max_tokens": max_tokens, "finish_reason": choice.finish_reason}
            if cache:
                write_json(path, result)
            return result

    def answer(self, prompt):
        for budget in (8192, 16384, 32768):
            try:
                return self.call(prompt, kind="answer", max_tokens=budget, thinking="provider_default", cache=False)
            except RuntimeError as exc:
                if "token limit" not in str(exc) or budget == 32768:
                    raise


class BridgeAdapter:
    method = "bridge"
    def __init__(self, corpus):
        # Reuse the unchanged completed v4 forest, summaries and context sidecar.
        import pickle
        from lab_1806_vec_db import VecDB
        from entity.ruler import enhance_spacy
        from rag_base.bridge_retrieval import get_bridge_record_cache, warm_bridge_forest
        from trag_tree.set_cuckoo_abstract_addresses import update_cuckoo_filter_with_abstract_addresses
        self.corpus = corpus
        key = corpus.v4_work.name
        forest = ROOT / "abstract_forest_cache" / f"abstract_forest_{key}_weighted-context-v4.pkl"
        data = pickle.loads(forest.read_bytes())
        if data.get("abstract_forest_only") or data.get("context_policy") != "entity-local-window-v1":
            raise RuntimeError("Incomplete v4 forest")
        self.forest = data["abstract_forest"]
        self.db = VecDB(str(ROOT / "vec_db_cache" / (key + ".db")))
        self.table = self.db.get_all_keys()[0]
        self.model = get_model()
        entities = getattr(corpus, "entities_file", None) or ROOT / (
            "extracted_data/aalcr_entities_list.txt" if corpus.name == "aalcr" else "extracted_data/medqa_textbook_entities_list.txt"
        )
        self.nlp = enhance_spacy(entities.read_text().splitlines(), language="en")
        os.environ["BRIDGE_CONTEXT_INDEX_PATH"] = str(corpus.v4_work / "entity_context.sqlite")
        update_cuckoo_filter_with_abstract_addresses(data["entity_abstract_address_map"])
        records = get_bridge_record_cache(self.db, self.table)
        warm_bridge_forest(self.forest, records, self.model)

    def retrieve(self, query, vector, scope):
        from rag_base.bridge_retrieval import retrieve_bridge_context, get_query_diagnostics
        result = retrieve_bridge_context(query=query, query_embedding=vector, db=self.db, table_name=self.table,
                                         forest=self.forest, nlp=self.nlp, embed_model=self.model, k=3, subfolder_path=scope or None,
                                         query_embedding_normalized=True)
        evidence = Evidence()
        evidence.sections["Global Background"] = result.global_abstracts
        evidence.sections["Logical Relations and Abstracts"] = result.relational_abstracts
        for row in result.chunks:
            evidence.sections["Factual Evidence"].append(f"[Chunk ID: C{row['chunk_id']} | source ID: {row['source_id']} | file: {row['source_file']}]\n{row['content']}")
        evidence.sources = (get_query_diagnostics() or {})["retrieved_sources"]
        evidence.diagnostics = dict(get_query_diagnostics() or {}, method=self.method)
        return evidence

    def close(self):
        from rag_base.bridge_retrieval import clear_bridge_retrieval_caches
        clear_bridge_retrieval_caches()


def get_model():
    from rag_base.embed_model import get_embed_model
    return get_embed_model()


def measured_query(item, corpus, retriever, api, builder):
    question = item.get("prompt", item.get("question", ""))
    scope = f"{item['document_category']}/{item['document_set_id']}" if corpus.name == "aalcr" else ""
    total_start = time.perf_counter()
    vector = get_model().encode([question], normalize_embeddings=True)[0]
    embedded = time.perf_counter()
    evidence = retriever.retrieve(question, vector, scope)
    searched = time.perf_counter()
    if not evidence.sources:
        raise RuntimeError("No source-backed evidence")
    if any(not allowed(source, scope) if "subfolder_path" in source else (scope and not source["source_file"].startswith(scope + "/")) for source in evidence.sources):
        raise RuntimeError("Evidence escaped document scope")
    prompt, context_tokens = builder.build(question, evidence)
    assembled = time.perf_counter()
    response = api.answer(prompt)
    finished = time.perf_counter()
    return {"question": question, "expected_answer": item.get("answer", item.get("expected_answer", "")),
            "answer": response["text"], "retrieval_time": assembled - total_start, "generation_time": finished - assembled,
            "time": finished - total_start, "query_embedding_time": embedded - total_start,
            "index_search_time": searched - embedded, "context_assembly_time": assembled - searched,
            "context_tokens": context_tokens, "prompt_sha256": sha(prompt), "model": api.model,
            "generation_max_tokens": response["max_tokens"], "usage": response["usage"],
            "retrieved_sources": evidence.sources, "retrieval_diagnostics": evidence.diagnostics,
            "method": retriever.method, "dataset": corpus.name, "protocol": VERSION}
