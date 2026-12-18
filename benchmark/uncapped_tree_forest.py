"""Compact FIFO trees for the ZIP Tree RAG unlimited-root replay."""

from collections import defaultdict
import random
import time

import numpy as np
from numba import njit

from benchmark.zip_entity_retrievers import ROOT_SEED, TREE_NODE_LIMIT, build_ruler, recognize


@njit
def expand(roots, edge_offsets, edges, capacity):
    entities = np.empty(capacity, dtype=np.int32)
    parents = np.empty(capacity, dtype=np.int32)
    first_child = np.empty(capacity, dtype=np.int32)
    child_count = np.empty(capacity, dtype=np.int32)
    tree_offsets = np.zeros(roots.size + 1, dtype=np.int32)
    visited = np.full(edge_offsets.size - 1, -1, dtype=np.int32)
    size = 0
    for i in range(roots.size):
        if size == capacity:
            return entities, parents, first_child, child_count, tree_offsets[:i + 1]
        root = roots[i]
        visited[root] = i
        entities[size] = root
        parents[size] = -1
        head = size
        tail = size + 1
        while head < tail:
            node = entities[head]
            first_child[head] = tail
            for j in range(edge_offsets[node], edge_offsets[node + 1]):
                child = edges[j]
                if visited[child] != i:
                    if tail == capacity:
                        return entities, parents, first_child, child_count, tree_offsets[:i + 1]
                    entities[tail] = child
                    parents[tail] = head
                    visited[child] = i
                    tail += 1
            child_count[head] = tail - first_child[head]
            head += 1
        size = tail
        tree_offsets[i + 1] = size
    return entities, parents, first_child, child_count, tree_offsets


@njit
def query_nodes(tree_offsets, entities, targets, slot_count):
    """Scan each rooted tree in FIFO order and return hits in query-entity order."""
    result = np.full((tree_offsets.size - 1, slot_count), -1, dtype=np.int32)
    for i in range(tree_offsets.size - 1):
        remaining = slot_count
        for node in range(tree_offsets[i], tree_offsets[i + 1]):
            column = targets[entities[node]]
            if column >= 0:
                result[i, column] = node
                remaining -= 1
                if remaining == 0:
                    break
    return result


class PackedTreeForest:
    def __init__(self, pairs, *, root_limit=None):
        self.names = sorted({name for pair in pairs for name in pair})
        self.name_ids = {name: i for i, name in enumerate(self.names)}
        subjects = {a for a, _ in pairs}
        roots = sorted({b for _, b in pairs} - subjects)
        random.Random(ROOT_SEED).shuffle(roots)
        self.candidate_roots = len(roots)
        chosen = roots if root_limit is None else roots[:root_limit]
        children = defaultdict(set)
        for subject, obj in pairs:
            children[self.name_ids[obj]].add(self.name_ids[subject])
        edges, offsets = [], [0]
        for i in range(len(self.names)):
            edges.extend(sorted(children[i]))
            offsets.append(len(edges))
        data = expand(np.asarray([self.name_ids[n] for n in chosen], dtype=np.int32),
                      np.asarray(offsets, dtype=np.int32), np.asarray(edges, dtype=np.int32), TREE_NODE_LIMIT)
        entities, parents, child_start, child_count, self.offsets = data
        size = int(self.offsets[-1])
        self.entities = entities[:size].copy()
        self.parents = parents[:size].copy()
        self.child_start = child_start[:size].copy()
        self.child_count = child_count[:size].copy()
        self.node_budget_hit = self.tree_count < len(chosen)

    @property
    def tree_count(self):
        return len(self.offsets) - 1

    def describe(self):
        unique = int(np.unique(self.entities).size)
        return {"entity_names": len(self.names), "candidate_roots": self.candidate_roots,
                "trees": self.tree_count, "tree_total_nodes": int(self.entities.size), "tree_unique_nodes": unique,
                "coverage": unique / len(self.names), "node_budget": TREE_NODE_LIMIT, "node_budget_hit": self.node_budget_hit}

    def context(self, node):
        names = self.names
        entity = names[self.entities[node]]
        ancestors = []
        parent = self.parents[node]
        while parent >= 0 and len(ancestors) < 3:
            ancestors.append(names[self.entities[parent]])
            parent = self.parents[parent]
        result = f"在某个树型关系中，{entity}的向上的层级关系有：" + "、".join(reversed(ancestors)) if ancestors else ""
        count = self.child_count[node]
        if count:
            first = self.child_start[node]
            children = "、".join(names[i] for i in self.entities[first:first + count])
            result += ("；" if result else "") + f"{entity}的向下的子节点有：" + children
        return result + "。"

    def hits(self, terms):
        distinct = dict.fromkeys(terms)
        hits = []
        if not distinct:
            return hits
        slots = {word: i for i, word in enumerate(distinct)}
        targets = np.full(len(self.names), -1, dtype=np.int32)
        for word, slot in slots.items():
            if word in self.name_ids:
                targets[self.name_ids[word]] = slot
        nodes = query_nodes(self.offsets, self.entities, targets, len(slots))
        if len(terms) != len(distinct):
            nodes = nodes[:, [slots[word] for word in terms]]
        return nodes[nodes >= 0]


def rank_repeated_contexts(query, contexts, rank_k):
    from sentence_transformers import util
    import torch
    from rag_base.embed_model import get_embed_model

    if not len(contexts):
        return []
    distinct = list(dict.fromkeys(contexts))
    positions = {value: i for i, value in enumerate(distinct)}
    inverse = torch.tensor([positions[value] for value in contexts])
    model = get_embed_model()
    query_vector = model.encode(query, convert_to_tensor=True)
    embeddings = model.encode(distinct, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(query_vector, embeddings)[0]
    ordered = list(dict.fromkeys(inverse[scores[inverse].argsort(descending=True)].tolist()))
    normalized = util.normalize_embeddings(embeddings)[ordered].cpu()
    suppressed = torch.zeros(len(ordered), dtype=torch.bool)
    result = []
    for i, only_once in enumerate(ordered):
        if suppressed[i]:
            continue
        result.append(distinct[only_once])
        if len(result) == rank_k:
            break
        suppressed[i + 1:] |= (normalized[i + 1:] @ normalized[i]) > .9
    return result


class TreeRun:
    def __init__(self, pairs):
        self.forest = PackedTreeForest(pairs)
        self.nlp = build_ruler(self.forest.names)

    def contexts(self, query):
        started = time.perf_counter()
        entities = recognize(self.nlp, query.lower().strip())
        recognized = time.perf_counter()
        hits = self.forest.hits(entities)
        searched = time.perf_counter()
        candidates = [self.forest.context(int(pos)) for pos in hits]
        contexts = rank_repeated_contexts(query, candidates, self.forest.tree_count * len(entities))
        finished = time.perf_counter()
        return contexts, {"ner_s": recognized - started, "lookup_s": searched - recognized,
                          "context_rank_s": finished - searched, "ner_calls": 1, "query_entities": len(entities),
                          "logical_lookup_calls": self.forest.tree_count * len(entities), "matched_nodes": len(hits),
                          "unique_candidate_contexts": len(set(candidates)), "ranked_contexts": len(contexts)}
