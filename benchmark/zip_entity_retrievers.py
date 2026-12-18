"""Entity retrieval paths from supplement methods 1 (BFS) and 9 (Graph)."""
from collections import defaultdict, deque
from contextlib import closing
import json
import random
import sqlite3
import time
from unicodedata import normalize

from ann.ann_calc import ANNMapping
from grag_graph.node import EntityNode as GraphNode
from trag_tree.node import EntityNode as TreeNode
from trag_tree.tree import EntityTree


TREE_LIMIT = 50
TREE_NODE_LIMIT = 2_000_000
ROOT_SEED = 42


def _source_relations(corpus):
    directory = corpus.directory / "relations-v2"
    manifest = json.loads((directory / "manifest.json").read_text())
    if not manifest["complete"]:
        raise RuntimeError("The shared source relation index is incomplete")
    uri = f"file:{directory / 'relations.sqlite'}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as database:
        relations = [
            row
            for (records,) in database.execute("SELECT records FROM groups ORDER BY id")
            for row in json.loads(records)
        ]
    if len(relations) != manifest["supported_relations"]:
        raise RuntimeError("Stored relations do not match their manifest")
    for relation in relations:
        metadata = corpus.metadata[relation["chunk_id"]]
        yield relation["subject"], relation["object"], metadata


def load_relations(corpus):
    grouped = defaultdict(list)
    for subject, obj, metadata in _source_relations(corpus):
        scope = metadata["subfolder_path"] if corpus.name == "aalcr" else ""
        grouped[scope].append((subject, obj))
    return grouped


def load_graph_relation_groups(corpus):
    """Preserve the global index's order and retain file-level edge support."""
    grouped = defaultdict(list)
    neighbors_by_file = defaultdict(lambda: defaultdict(set))
    for subject, obj, metadata in _source_relations(corpus):
        grouped[metadata["subfolder_path"]].append((subject, obj))
        path = normalize("NFC", metadata["source_file"])
        neighbors_by_file[path][subject].add(obj)
        neighbors_by_file[path][obj].add(subject)
    return grouped, neighbors_by_file


def graph_neighbors_for_files(neighbors_by_file, source_files):
    neighbors = defaultdict(set)
    for path in source_files:
        for entity, adjacent in neighbors_by_file.get(path, {}).items():
            neighbors[entity].update(adjacent)
    return neighbors


def entity_patterns(names):
    for name in names:
        clean = name.strip()
        if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in "'\"":
            clean = clean[1:-1].strip()
        if clean:
            yield clean.lower().split()


def build_ruler(names, *, reference=False):
    import spacy
    from spacy.tokens import Doc

    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"phrase_matcher_attr": "LOWER"})
    if reference:
        ruler.add_patterns([
            {"label": "EXTRA", "pattern": [{"LOWER": token} for token in words]}
            for words in entity_patterns(names)
        ])
    else:
        # A trie over the same LOWER token sequences. Use Doc(words=...) so
        # punctuation is not split differently when creating the patterns.
        ruler.phrase_matcher.add("EXTRA", [Doc(nlp.vocab, words=words) for words in entity_patterns(names)])
    return nlp


def recognize(nlp, lowered_query):
    return [entity.text for entity in nlp(lowered_query).ents if entity.label_ == "EXTRA"]


def build_tree_forest(pairs):
    parents = {subject for subject, _ in pairs}
    roots = sorted({obj for _, obj in pairs} - parents)
    random.Random(ROOT_SEED).shuffle(roots)
    child_names = defaultdict(set)
    for subject, obj in pairs:
        child_names[obj].add(subject)
    ordered = {key: sorted(children) for key, children in child_names.items()}
    forest, count = [], 0
    for root in roots:
        tree = EntityTree.__new__(EntityTree)
        tree.root = TreeNode(root, search_method=1)
        tree.search_method = 1
        tree.all_nodes = {root: tree.root}
        queue = deque([tree.root])
        while queue:
            parent = queue.popleft()
            for name in ordered.get(parent.entity, ()):
                if name in tree.all_nodes:
                    continue
                node = TreeNode(name, search_method=1)
                tree.all_nodes[name] = node
                parent.add_children(node)
                queue.append(node)
        if count + len(tree.all_nodes) > TREE_NODE_LIMIT:
            break
        count += len(tree.all_nodes)
        forest.append(tree)
        # The original builder checks '>' after appending the tree.
        if len(forest) > TREE_LIMIT:
            break
    return forest


def build_graph_index(pairs):
    nodes = {}
    for subject, obj in pairs:
        if subject not in nodes:
            nodes[subject] = GraphNode(subject)
        if obj not in nodes:
            nodes[obj] = GraphNode(obj)
        nodes[subject].add_neighbor(nodes[obj])
        nodes[obj].add_neighbor(nodes[subject])
    index = ANNMapping()
    for name, node in nodes.items():
        index.add_instance(name, [node])
    index.build_index()
    return index


class ZipEntityScope:
    def __init__(self, pairs, seed=42):
        self.names = sorted({name for pair in pairs for name in pair})
        self.nlp = build_ruler(self.names)
        self.forest = build_tree_forest(pairs)
        self.graph = build_graph_index(pairs)
        self.seed = seed

    def describe(self):
        return {
            "entity_names": len(self.names),
            "trees": len(self.forest),
            "tree_total_nodes": sum(len(tree.all_nodes) for tree in self.forest),
            "tree_unique_nodes": len({key for tree in self.forest for key in tree.all_nodes}),
            "graph_search": self.graph.nn_model._fit_method,
        }

    def contexts(self, query, method, rank_contexts, *, allowed_graph_neighbors=None):
        lowered_query = query.lower().strip()
        found = []
        ner_s = lookup_s = 0.0
        ner_calls = lookup_calls = mentions = 0
        if method == "tree_bfs":
            for tree in self.forest:
                start = time.perf_counter()
                entities = recognize(self.nlp, lowered_query)
                recognized = time.perf_counter()
                ner_s += recognized - start
                ner_calls += 1
                mentions += len(entities)
                for name in entities:
                    hit = tree.bfs_search(name)
                    if hit is not None:
                        found.append(hit)
                lookup_s += time.perf_counter() - recognized
                lookup_calls += len(entities)
        elif method == "graph_entity":
            start = time.perf_counter()
            entities = recognize(self.nlp, lowered_query)
            recognized = time.perf_counter()
            for name in entities:
                found.extend(self.graph.find_nearest(name))
            lookup_s = time.perf_counter() - recognized
            ner_s = recognized - start
            mentions = lookup_calls = len(entities)
            ner_calls = 1
            random.Random(self.seed).shuffle(found)
        else:
            raise ValueError(f"Unsupported ZIP method {method}")
        start = time.perf_counter()
        if method == "graph_entity" and allowed_graph_neighbors is not None:
            candidates = [node.get_context(allowed_graph_neighbors.get(node.entity, ())) for node in found]
            candidates = [context for context in candidates if context]
        else:
            candidates = [node.get_context() for node in found]
        contexts = rank_contexts(query, candidates, mentions)
        return contexts, {
            "ner_s": ner_s, "lookup_s": lookup_s, "context_rank_s": time.perf_counter() - start,
            "ner_calls": ner_calls, "lookup_calls": lookup_calls, "recognized_mentions": mentions,
            "matched_nodes": len(found), "ranked_contexts": len(contexts),
        }
