"""RAPTOR reproduction: UMAP, BIC-selected soft GMM, recursive summaries.

Algorithm reference: https://github.com/parthsarthi03/raptor (MIT).
Integer-index tracking replaces the reference's quadratic embedding broadcast.
Source files form independent trees; retrieval collapses all their levels.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from benchmark.same_api_common import Evidence, get_model, read_json, sha, write_json
from benchmark.source_windows import source_windows

SEED = 224


def soft_labels(values, threshold=.1):
    from sklearn.mixture import GaussianMixture
    best, score = None, float("inf")
    for components in range(1, min(50, len(values))):
        model = GaussianMixture(n_components=components, random_state=SEED, reg_covar=1e-6).fit(values)
        bic = model.bic(values)
        if bic < score:
            best, score = model, bic
    probabilities = best.predict_proba(values)
    # The reference can leave a point unassigned; retain its most likely cluster.
    return [np.flatnonzero(row > threshold).tolist() or [int(row.argmax())] for row in probabilities], best.n_components


def reduce_vectors(values, *, local=False):
    from umap import UMAP
    dimensions = min(10, len(values) - 2)
    neighbors = min(len(values) - 1, 10 if local else max(2, int((len(values) - 1) ** .5)))
    return UMAP(n_components=dimensions, n_neighbors=neighbors, metric="cosine", random_state=SEED,
                n_jobs=1, init="random").fit_transform(values)


def two_stage_clusters(values):
    if len(values) <= 11:
        return [list(range(len(values)))]
    global_labels, count = soft_labels(reduce_vectors(values))
    result = []
    for label in range(count):
        ids = np.asarray([i for i, membership in enumerate(global_labels) if label in membership], dtype=np.int64)
        if not len(ids):
            continue
        if len(ids) <= 11:
            result.append(ids.tolist()); continue
        local_labels, local_count = soft_labels(reduce_vectors(values[ids], local=True))
        for local in range(local_count):
            selected = ids[[i for i, membership in enumerate(local_labels) if local in membership]].tolist()
            if selected:
                result.append(selected)
    if set(i for group in result for i in group) != set(range(len(values))):
        raise RuntimeError("Soft GMM lost source nodes")
    return result


def token_bounded_clusters(nodes, encoding, statistics, depth=0):
    vectors = np.asarray([n["vector"] for n in nodes], dtype=np.float32)
    groups = two_stage_clusters(vectors)
    result = []
    for ids in groups:
        selected = [nodes[i] for i in ids]
        unique_text = list(dict.fromkeys(n["text"] for n in selected))
        length = sum(len(encoding.encode(text, disallowed_special=())) for text in unique_text)
        if len(ids) == 1 or length <= 3500:
            result.append([n["id"] for n in selected]); continue
        if len(ids) == len(nodes) or depth >= 12:
            from sklearn.cluster import KMeans
            labels = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(vectors[ids])
            statistics["nonprogress_semantic_bisections"] += 1
            if len(set(labels)) < 2:
                # Identical embeddings with distinct long tails: deterministic
                # token packing is a last-resort budget/termination guard.
                statistics["degenerate_token_packing"] += 1
                packed, used = [], 0
                for node in selected:
                    size = len(encoding.encode(node["text"], disallowed_special=()))
                    if packed and used + size > 3500:
                        result.append(packed); packed, used = [], 0
                    packed.append(node["id"]); used += size
                if packed:
                    result.append(packed)
                continue
            subgroups = [[selected[j] for j, value in enumerate(labels) if value == label] for label in sorted(set(labels))]
        else:
            subgroups = [selected]
        for subgroup in subgroups:
            result.extend(token_bounded_clusters(subgroup, encoding, statistics, depth + 1))
    return result


def prepared_raptor_nodes(corpus, chunk_ids, encoding):
    nodes, windowed = [], []
    for cid in chunk_ids:
        text = corpus.chunks[cid]
        oversized = len(encoding.encode(text, disallowed_special=())) > 3500
        windows = source_windows(text, encoding, max_tokens=3000) if oversized else [(0, len(text), text)]
        for start, end, content in windows:
            node = {"id": len(nodes), "text": content, "vector": corpus.vectors[cid], "level": 0,
                    "chunk_ids": [cid], "children": [], "raw_id": cid}
            if oversized:
                node["source_span"] = [start, end]
                windowed.append(node)
            nodes.append(node)
    if windowed:
        vectors = get_model().encode([n["text"] for n in windowed], normalize_embeddings=True, batch_size=64)
        for node, vector in zip(windowed, vectors):
            node["vector"] = vector
    return nodes


def build_raptor(corpus, api, workers=32):
    import tiktoken
    encoding = tiktoken.get_encoding("cl100k_base")
    directory = corpus.directory / "raptor"
    directory.mkdir(exist_ok=True)
    identity = {**corpus.identity, "model": api.model, "endpoint": api.base, "seed": SEED,
                "layers": 5, "summary_tokens": 100, "cluster_tokens": 3500, "soft_threshold": .1,
                "BIC_components": "1..min(49,N-1)", "grouping": "original source file", "leaf_policy": "shared prepared chunks",
                "oversized_source_windows": "chunks over 3500 tokens: exact 3000-token windows, 160-char overlap, original IDs"}
    manifest = directory / "manifest.json"
    if manifest.exists():
        old_identity = read_json(manifest)["identity"]
        compatible = {k:v for k,v in old_identity.items() if k != "oversized_source_windows"} == {k:v for k,v in identity.items() if k != "oversized_source_windows"}
        if not compatible:
            raise RuntimeError("RAPTOR index identity changed")
    write_json(manifest, {"identity": identity, "complete": False})
    from tqdm import tqdm
    source_workers = min(len(corpus.files), int(os.getenv("RAPTOR_SOURCE_WORKERS", "3")))
    summary_workers = max(1, workers // max(1, source_workers))

    def build_source(pair):
        filename, chunk_ids = pair
        oversized = any(len(encoding.encode(corpus.chunks[cid], disallowed_special=())) > 3500 for cid in chunk_ids)
        book = directory / sha(filename + ("|window-v2" if oversized else ""))[:16]
        book.mkdir(exist_ok=True)
        if (book / "complete.json").exists():
            return read_json(book / "complete.json")
        nodes = prepared_raptor_nodes(corpus, chunk_ids, encoding)
        raw_nodes = len(nodes)
        current = list(nodes)
        statistics = {"nonprogress_semantic_bisections": 0, "degenerate_token_packing": 0}
        for level in range(1, 6):
            if len(current) <= 11:
                break
            layer_path = book / f"layer_{level}.json"
            vector_path = book / f"layer_{level}.npy"
            if layer_path.exists() and vector_path.exists():
                saved = read_json(layer_path)
                vectors = np.load(vector_path)
                parents = [dict(row, vector=vector) for row, vector in zip(saved["nodes"], vectors)]
                statistics = saved["statistics"]
            else:
                cluster_path = book / f"clusters_{level}.json"
                if cluster_path.exists():
                    saved = read_json(cluster_path); clusters, statistics = saved["clusters"], saved["statistics"]
                else:
                    print(f"RAPTOR {filename} level {level}: UMAP/GMM on {len(current)} nodes", flush=True)
                    clusters = token_bounded_clusters(current, encoding, statistics)
                    write_json(cluster_path, {"clusters": clusters, "statistics": statistics})
                lookup = {n["id"]: n for n in current}
                if set(i for group in clusters for i in group) != set(lookup):
                    raise RuntimeError("RAPTOR layer lost child nodes")
                def summarize(pair):
                    j, group = pair
                    texts = list(dict.fromkeys(lookup[i]["text"] for i in group))
                    prompt = "Write a summary of the following, including as many key details as possible. Use at most 100 tokens. Return only the summary.\n\n" + "\n\n".join(texts)
                    response = api.call(prompt, kind="raptor_summary", max_tokens=1024, thinking="disabled")
                    text = encoding.decode(encoding.encode(response["text"], disallowed_special=())[:100])
                    return j, {"id": len(nodes) + j, "text": text, "level": level,
                               "chunk_ids": sorted({cid for i in group for cid in lookup[i]["chunk_ids"]}),
                               "children": group, "raw_id": None}
                parents = [None] * len(clusters)
                with ThreadPoolExecutor(max_workers=summary_workers) as pool:
                    futures = [pool.submit(summarize, pair) for pair in enumerate(clusters)]
                    for future in tqdm(as_completed(futures), total=len(futures), desc=f"RAPTOR summaries L{level}", unit="node"):
                        j, parents[j] = future.result()
                vectors = get_model().encode([n["text"] for n in parents], normalize_embeddings=True, batch_size=64, show_progress_bar=True)
                np.save(vector_path, vectors)
                write_json(layer_path, {"nodes": parents, "statistics": statistics})
                parents = [dict(row, vector=vector) for row, vector in zip(parents, vectors)]
            nodes.extend(parents); current = parents
        records = [{k: v for k, v in n.items() if k != "vector" and (k != "text" or n["raw_id"] is None)} for n in nodes]
        write_json(book / "nodes.json", records)
        np.save(book / "vectors.npy", np.asarray([n["vector"] for n in nodes], dtype=np.float32))
        report = {"source_file": filename, "book": book.name, "raw_nodes": raw_nodes,
                  "raw_chunk_count": len(chunk_ids), "oversized_windows": sum("source_span" in n for n in nodes), "all_nodes": len(nodes),
                  "highest_level": max(n["level"] for n in nodes), **statistics}
        write_json(book / "complete.json", report)
        return report

    with ThreadPoolExecutor(max_workers=max(1, source_workers)) as pool:
        reports = list(tqdm(pool.map(build_source, corpus.files.items()), total=len(corpus.files),
                            desc=f"{corpus.name} RAPTOR source trees", unit="file"))
    write_json(manifest, {"identity": identity, "complete": True, "source_workers": source_workers, "trees": reports})
    return directory


class RaptorRetriever:
    method = "raptor"
    def __init__(self, corpus, directory):
        import faiss
        self.corpus, self.scopes = corpus, {}
        manifest = read_json(directory / "manifest.json")
        if not manifest["complete"]:
            raise RuntimeError("Incomplete RAPTOR forest")
        for tree in manifest["trees"]:
            records = read_json(directory / tree["book"] / "nodes.json")
            vectors = np.load(directory / tree["book"] / "vectors.npy")
            scope = corpus.metadata[records[0]["raw_id"]]["subfolder_path"] if corpus.name == "aalcr" else ""
            data = self.scopes.setdefault(scope, {"nodes": [], "vectors": []})
            for row in records:
                row["source_file"] = tree["source_file"]
                row["node_id"] = "R" + tree["book"] + "_" + str(row["id"])
            data["nodes"].extend(records); data["vectors"].append(vectors)
        for scope, data in self.scopes.items():
            index = faiss.IndexFlatIP(corpus.vectors.shape[1])
            index.add(np.ascontiguousarray(np.concatenate(data.pop("vectors")), dtype=np.float32))
            data["index"] = index

    def retrieve(self, query, vector, scope):
        data = self.scopes[scope]
        scores, ids = data["index"].search(np.asarray([vector], dtype=np.float32), min(3, len(data["nodes"])))
        result, selected = Evidence(), []
        for score, i in zip(scores[0], ids[0]):
            node = data["nodes"][i]
            if node["raw_id"] is not None:
                raw = self.corpus.raw_evidence([(node["raw_id"], float(score))])
                if node.get("source_span"):
                    start, end = node["source_span"]
                    meta = self.corpus.metadata[node["raw_id"]]
                    raw.sections["Factual Evidence"] = [f"[Chunk ID: C{node['raw_id']} | span: {start}:{end} | source ID: {meta['source_id']} | file: {node['source_file']}]\n{self.corpus.chunks[node['raw_id']][start:end]}"]
                    raw.sources[0]["source_span"] = [start, end]
                result.sections["Factual Evidence"].extend(raw.sections["Factual Evidence"]); result.sources.extend(raw.sources)
            else:
                meta = self.corpus.metadata[node["chunk_ids"][0]]
                section = "Global Background" if node["level"] >= 2 else "Logical Relations and Abstracts"
                result.sections[section].append(f"[Abstract ID: {node['node_id']} | level: {node['level']} | source ID: {meta['source_id']} | file: {node['source_file']}]\n{node['text']}")
                result.sources.append({**meta, "abstract_id": node["node_id"], "covered_chunk_ids": node["chunk_ids"], "similarity": float(score)})
            selected.append({"id": node["node_id"], "level": node["level"]})
        result.diagnostics = {"method": self.method, "search": "collapsed all-level exact cosine", "selected": selected,
                              "searched_nodes": len(data["nodes"])}
        return result
