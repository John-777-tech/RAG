"""Source-backed typed graph and ANN entity-tree baselines (new isolated indexes)."""
from __future__ import annotations

import json
import re
import sqlite3
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from benchmark.same_api_common import Evidence, get_model, normalize, read_json, write_json
from benchmark.source_windows import relation_source_groups


def parse_relations(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("relations"), list):
        raise ValueError("Expected a relations list")
    return data["relations"]


def validate_relations(rows, corpus, allowed_ids):
    valid, rejected, seen = [], 0, set()
    generic = {"patient", "patients", "person", "people", "company", "author", "study", "it", "they", "this", "that", "the"}
    for row in rows:
        try:
            if not isinstance(row["subject"], str) or not isinstance(row["object"], str):
                raise ValueError()
            subject, obj = normalize(row["subject"]), normalize(row["object"])
            relation = normalize(row["relation"])
            cid = int(row["chunk_id"])
            quote = normalize(row["evidence_quote"])
            if cid not in allowed_ids or not (2 <= len(subject) <= 120 and 2 <= len(obj) <= 120):
                raise ValueError()
            source = normalize(corpus.chunks[cid])
            if subject == obj or subject in generic or obj in generic or not re.fullmatch(r"[a-z][a-z0-9_ -]{1,70}", relation):
                raise ValueError()
            if subject not in source or obj not in source or len(quote) < 10 or quote not in source:
                raise ValueError()
            key = (subject, relation, obj, cid)
            if key not in seen:
                valid.append({"subject": subject, "relation": relation, "object": obj, "chunk_id": cid, "quote": row["evidence_quote"]})
                seen.add(key)
        except (ValueError, KeyError, TypeError):
            rejected += 1
    return valid, rejected


def source_groups(corpus, size=10):
    return [ids[start:start + size] for ids in corpus.files.values() for start in range(0, len(ids), size)]


def build_relations(corpus, api, workers=32):
    import tiktoken
    directory = corpus.directory / "relations-v2"
    directory.mkdir(exist_ok=True)
    groups = relation_source_groups(corpus, tiktoken.get_encoding("cl100k_base"))
    identity = {**corpus.identity, "model": api.model, "endpoint": api.base, "group_size": 10, "max_relations_per_group": 40,
                "definition": "LLM typed relations with literal source entity and quotation validation",
                "source_window_tokens": 3000, "group_token_budget": 6000, "window_overlap_chars": 160}
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path)["identity"] != identity:
        raise RuntimeError("Relation index identity changed")
    write_json(manifest_path, {"identity": identity, "complete": False})
    connection = sqlite3.connect(directory / "relations.sqlite")
    connection.execute("CREATE TABLE IF NOT EXISTS groups(id INTEGER PRIMARY KEY, records TEXT NOT NULL, rejected INTEGER NOT NULL)")
    done = {row[0] for row in connection.execute("SELECT id FROM groups")}
    def extract(gid):
        units = groups[gid]
        ids = {unit[0] for unit in units}
        source = "\n\n".join(f"[Chunk ID: {i}]\n{text}" for i, start, end, text in units)
        prompt = ("Extract up to 40 important, explicit factual subject-relation-object triples from these source chunks. "
                  "Use specific named or scientific entities, avoiding generic actors such as patient, company, author and pronouns. "
                  "Both subject and object must occur literally in the cited chunk. Relation must be a short English predicate. "
                  "Do not infer unsupported facts. Cite one provided chunk_id and an exact evidence_quote of at least 10 characters. "
                  "Return JSON only: {\"relations\":[{\"subject\":\"...\",\"relation\":\"...\",\"object\":\"...\",\"chunk_id\":0,\"evidence_quote\":\"...\"}]}. "
                  "An empty relations list is allowed for chunks without factual relationships.\n\n" + source)
        for budget in (8192, 16384, 32768):
            try:
                response = api.call(prompt, kind="relation_extraction", max_tokens=budget, thinking="disabled", validator=parse_relations)
                break
            except RuntimeError as error:
                if "token limit" not in str(error) or budget == 32768:
                    raise
        records, rejected = validate_relations(parse_relations(response["text"]), corpus, ids)
        # A valid raw-chunk quote must also be present in this request's window.
        supported = []
        for record in records:
            if any(cid == record["chunk_id"] and normalize(record["quote"]) in normalize(text)
                   and record["subject"] in normalize(text) and record["object"] in normalize(text)
                   for cid, start, end, text in units):
                supported.append(record)
            else:
                rejected += 1
        records = supported
        return gid, records, rejected
    from tqdm import tqdm
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(extract, gid): gid for gid in range(len(groups)) if gid not in done}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"{corpus.name} typed-relation groups", unit="group"):
            gid, records, rejected = future.result()
            with connection:
                connection.execute("INSERT INTO groups VALUES(?,?,?)", (gid, json.dumps(records), rejected))
    rows, rejected = [], 0
    for _, encoded, dropped in connection.execute("SELECT * FROM groups ORDER BY id"):
        rows.extend(json.loads(encoded)); rejected += dropped
    connection.close()
    if not rows:
        raise RuntimeError("No source-backed relations; refusing to label dense retrieval as graph/tree")
    write_json(manifest_path, {"identity": identity, "complete": True, "groups": len(groups),
                               "source_chunks": len({unit[0] for group in groups for unit in group}),
                               "source_windows": sum(map(len, groups)),
                               "supported_relations": len(rows), "invalid_relations_dropped": rejected})
    return rows


def spanning_edges(names, edges):
    """Acyclic, source-edge spanning forest; every entity remains represented."""
    adjacency = [[] for _ in names]
    indegree = np.zeros(len(names), dtype=np.int32)
    for i, (a, b) in enumerate(edges):
        adjacency[a].append((b, i)); adjacency[b].append((a, i)); indegree[b] += 1
    roots = sorted(range(len(names)), key=lambda i: (indegree[i] != 0, names[i]))
    visited, kept = set(), []
    for root in roots:
        if root in visited:
            continue
        visited.add(root); queue = deque([root])
        while queue:
            node = queue.popleft()
            for neighbor, edge in sorted(adjacency[node], key=lambda pair: (names[pair[0]], pair[1])):
                if neighbor not in visited:
                    visited.add(neighbor); kept.append(edge); queue.append(neighbor)
    return kept


class EntityStructures:
    def __init__(self, corpus, relations):
        import faiss
        self.corpus, self.relations = corpus, relations
        self.names = sorted({row[k] for row in relations for k in ("subject", "object")})
        lookup = {name: i for i, name in enumerate(self.names)}
        self.endpoints = [(lookup[r["subject"]], lookup[r["object"]]) for r in relations]
        directory = corpus.directory / "relations-v2"
        entity_path = directory / "entity_names.json"
        if entity_path.exists() and read_json(entity_path) != self.names:
            raise RuntimeError("Entity-vector order mismatch")
        write_json(entity_path, self.names)
        path, progress = directory / "entity_vectors.npy", directory / "entity_vector_progress.json"
        done = read_json(progress)["next"] if progress.exists() else 0
        vectors = np.lib.format.open_memmap(path, mode="r+" if progress.exists() else "w+", dtype=np.float32,
                                           shape=(len(self.names), corpus.vectors.shape[1]))
        from tqdm import tqdm
        for start in tqdm(range(done, len(self.names), 256), desc=f"{corpus.name} entity embeddings", unit="batch"):
            end = min(start + 256, len(self.names))
            vectors[start:end] = get_model().encode(self.names[start:end], normalize_embeddings=True, batch_size=64)
            vectors.flush(); write_json(progress, {"next": end})
        self.vectors = vectors
        self.scopes = {}
        scopes = {corpus.metadata[r["chunk_id"]]["subfolder_path"] if corpus.name == "aalcr" else "" for r in relations}
        for scope in sorted(scopes):
            edge_ids = [i for i, r in enumerate(relations) if corpus.name != "aalcr" or corpus.metadata[r["chunk_id"]]["subfolder_path"] == scope]
            node_ids = sorted({node for i in edge_ids for node in self.endpoints[i]})
            ann = faiss.IndexHNSWFlat(corpus.vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            ann.hnsw.efConstruction, ann.hnsw.efSearch = 80, 64
            ann.add(np.ascontiguousarray(vectors[node_ids]))
            local_names = [self.names[i] for i in node_ids]
            local_lookup = {nid: i for i, nid in enumerate(node_ids)}
            local_edges = [(local_lookup[self.endpoints[i][0]], local_lookup[self.endpoints[i][1]]) for i in edge_ids]
            kept = [edge_ids[i] for i in spanning_edges(local_names, local_edges)]
            self.scopes[scope] = {"ann": ann, "nodes": node_ids,
                                  "graph": self.adjacency(edge_ids), "tree": self.adjacency(kept),
                                  "graph_edges": len(edge_ids), "tree_edges": len(kept)}
        write_json(directory / "structures_report.json", {"entities": len(self.names), "relations": len(relations),
            "ANN": "FAISS HNSW32 cosine; efConstruction80 efSearch64", "tree": "source-edge spanning forest",
            "scopes": {scope: {k: d[k] for k in ["graph_edges", "tree_edges"]} for scope, d in self.scopes.items()}})

    def adjacency(self, edge_ids):
        result = {}
        for i in edge_ids:
            a, b = self.endpoints[i]
            result.setdefault(a, []).append((b, i)); result.setdefault(b, []).append((a, i))
        return result


class StructuredRetriever:
    def __init__(self, structures, method):
        self.data, self.corpus, self.method = structures, structures.corpus, method

    def retrieve(self, query, vector, scope):
        data = self.data.scopes.get(scope)
        if data is None:
            result = self.corpus.raw_evidence(self.corpus.dense_ids(vector, scope))
            result.diagnostics = {"method": self.method, "fallback": True, "reason": "no source-supported relation scope"}
            return result
        _, local = data["ann"].search(np.asarray([vector], dtype=np.float32), min(5, len(data["nodes"])))
        seeds = [data["nodes"][i] for i in local[0] if i >= 0]
        visited, frontier, used_edges = set(seeds), seeds, set()
        adjacency = data[self.method]
        actual_hops = 0
        for hop in range(1, 4):
            candidates = {}
            for node in frontier:
                for neighbor, edge in adjacency.get(node, []):
                    if neighbor not in visited:
                        candidates.setdefault(neighbor, set()).add(edge)
                    else:
                        used_edges.add(edge)
            if not candidates:
                break
            ids = np.asarray(sorted(candidates), dtype=np.int64)
            scores = np.asarray(self.data.vectors[ids]) @ vector
            selected = ids[np.lexsort((ids, -scores))[:max(0, 128 - len(visited))]].tolist()
            if not selected:
                break
            for node in selected:
                used_edges.update(candidates[node])
            visited.update(selected); frontier = selected; actual_hops = hop
        for node in visited:
            used_edges.update(i for neighbor, i in adjacency.get(node, []) if neighbor in visited)
        candidate_chunks = {self.data.relations[i]["chunk_id"] for i in used_edges}
        fallback = not candidate_chunks
        ranked = self.corpus.dense_ids(vector, scope) if fallback else self.corpus.rank_subset(vector, candidate_chunks, scope)
        result = self.corpus.raw_evidence(ranked)
        scored_edges = sorted(used_edges, key=lambda i: (-float((self.data.vectors[self.data.endpoints[i][0]] + self.data.vectors[self.data.endpoints[i][1]]) @ vector), i))[:24]
        for i in scored_edges:
            row = self.data.relations[i]; cid = row["chunk_id"]; meta = self.corpus.metadata[cid]
            result.sections["Logical Relations and Abstracts"].append(f"[Relation | Chunk ID: C{cid} | source ID: {meta['source_id']} | file: {meta['source_file']}]\n{row['subject']} --{row['relation']}--> {row['object']}\nSupport: {row['quote']}")
            result.sources.append({"chunk_id": cid, **meta, "relation_id": i})
        result.diagnostics = {"method": self.method, "ANN_seeds": seeds, "visited_entities": len(visited),
                              "actual_hops": actual_hops, "used_edges": len(used_edges), "candidate_chunks": len(candidate_chunks),
                              "fallback": fallback, "directed_relations": True, "traversal": "both incident directions"}
        return result
