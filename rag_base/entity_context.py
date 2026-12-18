"""Source-only entity importance and persistent entity/context fingerprints."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import RLock

from rag_base.bridge_enhancements import embedding_to_lsh_signature

IMPORTANCE_POLICY = "tfidf-position-product-v1"
CONTEXT_POLICY = "entity-local-window-v1"


def normalize_entity(text: str) -> str:
    return " ".join(str(text).casefold().split())


@lru_cache(maxsize=1)
def _stop_words():
    from spacy.lang.en.stop_words import STOP_WORDS
    return frozenset(STOP_WORDS) | {"following", "question", "answer", "option", "options"}


def informative_entity(entity: str) -> bool:
    entity = normalize_entity(entity)
    terms = re.findall(r"\w+", entity)
    return bool(terms) and len(entity) <= 160 and not all(t in _stop_words() for t in terms)


def entity_quality(entity: str) -> float:
    terms = re.findall(r"\w+", entity)
    if not informative_entity(entity):
        return 0.0
    if len("".join(terms)) == 1:
        return 0.25
    if not any(character.isalpha() for character in entity):
        return 0.5
    return 1.0


def importance_score(entity, count, first_position, text_length, df, document_count):
    if not count or not document_count:
        return 0.0
    idf = (math.log((document_count + 1) / (df + 1)) + 1.0) / (math.log(document_count + 1) + 1.0)
    position = 1.0 - min(max(first_position / max(text_length, 1), 0.0), 1.0)
    return round((1.0 - math.exp(-count)) * idf * (0.65 + 0.35 * position) * entity_quality(entity), 6)


class EntityImportance:
    def __init__(self, entities, document_count=0, document_frequency=None):
        import spacy
        from spacy.matcher import PhraseMatcher
        self.entities = sorted({normalize_entity(e) for e in entities if informative_entity(e)})
        self.canonical = {e: e for e in self.entities}
        self.document_count = document_count
        self.document_frequency = dict(document_frequency or {})
        self.nlp = spacy.blank("en")
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.matcher.add("ENTITY", list(self.nlp.pipe(self.entities, batch_size=512)))

    def statistics(self, doc):
        stats = {}
        for _, start, end in self.matcher(doc):
            span = doc[start:end]
            entity = self.canonical.get(normalize_entity(span.text))
            if entity is None:
                continue
            count, first = stats.get(entity, (0, span.start_char))
            stats[entity] = (count + 1, min(first, span.start_char))
        return stats

    def fit_groups(self, chunks, groups, *, threshold=0.18, limit=12):
        from tqdm import tqdm
        texts = ("\n".join(chunks[i] for i in group) for group in groups)
        statistics = []
        frequency = Counter()
        for doc in tqdm(self.nlp.pipe(texts, batch_size=128), total=len(groups), desc="Precompute entity importance", unit="group"):
            stats = self.statistics(doc)
            statistics.append((len(doc.text), stats))
            frequency.update(stats.keys())
        self.document_count = len(groups)
        self.document_frequency = dict(frequency)
        return [self._rank(stats, length, threshold, limit) for length, stats in statistics]

    def _rank(self, stats, length, threshold, limit):
        scored = {
            e: importance_score(e, count, first, length, self.document_frequency.get(e, self.document_count), self.document_count)
            for e, (count, first) in stats.items()
        }
        return dict(sorted(((e, value) for e, value in scored.items() if value >= threshold), key=lambda item: (-item[1], item[0]))[:limit])

    def rank_texts(self, texts, threshold=0.18, limit=12):
        doc = self.nlp.make_doc("\n".join(texts))
        return self._rank(self.statistics(doc), len(doc.text), threshold, limit)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.gz")
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump({"policy": IMPORTANCE_POLICY, "entities": self.entities, "document_count": self.document_count, "document_frequency": self.document_frequency}, stream)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if data["policy"] != IMPORTANCE_POLICY:
            raise ValueError("Entity importance policy mismatch")
        return cls(data["entities"], data["document_count"], data["document_frequency"])


_SCORERS = {}
_SCORER_LOCK = RLock()


def register_scorer(path, scorer):
    _SCORERS[str(Path(path).resolve())] = scorer


def load_scorer(path):
    key = str(Path(path).resolve())
    with _SCORER_LOCK:
        if key not in _SCORERS:
            _SCORERS[key] = EntityImportance.load(key)
        return _SCORERS[key]


@lru_cache(maxsize=8192)
def entity_pattern(entity):
    body = r"\s+".join(re.escape(term) for term in entity.split())
    return re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE)


def local_contexts(text, entity, *, max_chars=320, limit=2):
    """Return bounded, entity-containing windows with original character offsets."""
    if limit <= 0 or not normalize_entity(entity):
        return []
    contexts = []
    seen = set()
    for match in entity_pattern(entity).finditer(text):
        width = max(max_chars, match.end() - match.start() + 32)
        stride = max(width // 2, 1)
        start = max(0, (match.start() // stride) * stride - stride // 2)
        start = min(start, max(0, len(text) - width))
        if match.end() > start + width:
            start = match.end() - width
        end = min(len(text), start + width)
        if (start, end) in seen:
            continue
        seen.add((start, end))
        contexts.append({"text": text[start:end], "start": start, "end": end})
        if len(contexts) >= limit:
            break
    return contexts


def source_name(metadata):
    filename = str(metadata.get("source_file", "")).replace("\\", "/")
    folder = str(metadata.get("subfolder_path", "")).replace("\\", "/").strip("/")
    if filename and folder and not filename.startswith(folder + "/") and "/" not in filename:
        filename = folder + "/" + filename
    return filename


class ContextFingerprintIndex:
    """SQLite index stores each (entity, abstract, local context) fingerprint."""
    def __init__(self, path, *, encoder, bits=32, seed=0xB1D63, max_chars=320):
        if bits not in (16, 32):
            raise ValueError("Persistent entity-context fingerprints support 16 or 32 bits")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.config = {"policy": CONTEXT_POLICY, "encoder": encoder, "bits": bits, "seed": seed, "max_chars": max_chars}
        self.connection = sqlite3.connect(str(path))
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS contexts(hash TEXT PRIMARY KEY, text TEXT NOT NULL, signature INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS pairs(entity TEXT NOT NULL, node_id INTEGER NOT NULL, ordinal INTEGER NOT NULL,
                context_hash TEXT NOT NULL, source_id TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
                importance REAL NOT NULL, PRIMARY KEY(entity,node_id,ordinal));
            CREATE INDEX IF NOT EXISTS pairs_node ON pairs(node_id);
            CREATE TABLE IF NOT EXISTS node_vectors(node_id INTEGER PRIMARY KEY, content_hash TEXT NOT NULL, vector BLOB NOT NULL);
        """)
        stored = self.connection.execute("SELECT value FROM metadata WHERE key='config'").fetchone()
        encoded = json.dumps(self.config, sort_keys=True)
        if stored and stored[0] != encoded:
            raise ValueError("Persisted context fingerprint configuration mismatch")
        self.connection.execute("INSERT OR IGNORE INTO metadata VALUES('config',?)", (encoded,))
        self.connection.commit()

    def context_hash(self, text):
        return hashlib.sha256((json.dumps(self.config, sort_keys=True) + "\n" + text).encode()).hexdigest()

    def ensure_contexts(self, texts, model, batch_size=256):
        import numpy as np
        from tqdm import tqdm
        unique = {self.context_hash(text): text for text in texts}
        existing = {row[0] for row in self.connection.execute("SELECT hash FROM contexts")}
        missing = [(key, text) for key, text in unique.items() if key not in existing]
        for start in tqdm(range(0, len(missing), batch_size), desc="Persist local context fingerprints", unit="batch"):
            batch = missing[start:start + batch_size]
            vectors = model.encode([text for _, text in batch], normalize_embeddings=True, batch_size=64)
            records = [(key, text, embedding_to_lsh_signature(np.asarray(vector), self.config["bits"], self.config["seed"])) for (key, text), vector in zip(batch, vectors)]
            with self.connection:
                self.connection.executemany("INSERT OR REPLACE INTO contexts VALUES(?,?,?)", records)
        return unique

    def seed_context(self, text, vector):
        signature = embedding_to_lsh_signature(vector, self.config["bits"], self.config["seed"])
        self.connection.execute("INSERT OR IGNORE INTO contexts VALUES(?,?,?)", (self.context_hash(text), text, signature))

    def replace_pairs(self, pairs):
        with self.connection:
            self.connection.execute("DELETE FROM pairs")
            self.connection.executemany("INSERT INTO pairs VALUES(?,?,?,?,?,?,?,?)", pairs)
        missing = self.connection.execute("SELECT count(*) FROM pairs p LEFT JOIN contexts c ON c.hash=p.context_hash WHERE c.hash IS NULL").fetchone()[0]
        if missing:
            raise RuntimeError(f"Missing persistent context fingerprints for {missing} links")

    def load_signatures(self):
        result = {}
        rows = self.connection.execute("SELECT p.node_id,p.entity,c.signature FROM pairs p JOIN contexts c ON c.hash=p.context_hash ORDER BY p.node_id,p.entity,p.ordinal")
        for node_id, entity, signature in rows:
            result.setdefault(node_id, {}).setdefault(entity, []).append(signature)
        return {node_id: {entity: tuple(values) for entity, values in entities.items()} for node_id, entities in result.items()}

    def save_node_vectors(self, nodes, model):
        import numpy as np
        from tqdm import tqdm
        missing = []
        for node in nodes:
            if not getattr(node, "is_internal", False):
                continue
            digest = hashlib.sha256(node.get_content().encode()).hexdigest()
            row = self.connection.execute("SELECT content_hash FROM node_vectors WHERE node_id=?", (node.get_pair_id(),)).fetchone()
            if row is None or row[0] != digest:
                missing.append((node, digest))
        for start in tqdm(range(0, len(missing), 256), desc="Persist internal vectors", unit="batch"):
            batch = missing[start:start + 256]
            vectors = model.encode([node.get_content() for node, _ in batch], normalize_embeddings=True, batch_size=64)
            with self.connection:
                self.connection.executemany("INSERT OR REPLACE INTO node_vectors VALUES(?,?,?)", [(node.get_pair_id(), digest, np.asarray(vector, dtype=np.float32).tobytes()) for (node, digest), vector in zip(batch, vectors)])

    def node_vectors(self):
        import numpy as np
        return {node_id: np.frombuffer(blob, dtype=np.float32).tolist() for node_id, blob in self.connection.execute("SELECT node_id,vector FROM node_vectors")}

    def statistics(self):
        return {table: self.connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in ("contexts", "pairs", "node_vectors")}

    def close(self):
        self.connection.commit()
        self.connection.close()
