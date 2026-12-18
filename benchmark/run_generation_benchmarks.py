"""Run the main-table RAG variants on fixed AESLC and DART test panels."""

import argparse
from collections import defaultdict
from contextlib import closing
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
import sqlite3
import statistics
import sys
import time
from urllib.parse import urlsplit
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "work/same_api_100/deps")]
os.chdir(ROOT)
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

import numpy as np

from benchmark.generation_benchmark_data import DATASETS, RUN, TEST_COUNT, build_data, digest
from benchmark.raptor_collapsed_budget import CollapsedBudgetRaptor
from benchmark.same_api_common import Corpus, DenseRetriever, PromptBuilder, SharedAPI, get_model, read_json, write_json
from benchmark.same_api_graph import build_relations, validate_relations
from benchmark.same_api_raptor import build_raptor
from benchmark.verify_exact_bridge_recovery import configure
from benchmark.zip_entity_retrievers import ZipEntityScope, load_relations


METHODS = ("naive", "raptor", "tree_bfs", "graph_entity", "bridge_adaptive")
QUALITY = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore")
VERSION = "native-generation-train1000-v1"
MODEL = "deepseek-v4.1-flash"
TIMING_PROTOCOL = "warm-serial-zip-fifo"


class GenerationCorpus(Corpus):
    """Use the same retrievers with a global train-example index."""

    def __init__(self, dataset):
        from rag_base.build_index import collect_chunks
        from rag_base.semantic_index import _source_metadata

        dataset_report = build_data(dataset)
        self.name = dataset
        self.directory = RUN / dataset
        self.source = self.directory / "corpus.json"
        self.entities_file = self.directory / "entities.txt"
        self.key = f"{dataset}_{VERSION}-bridge-rag-v4-entity-context"
        self.v4_work = ROOT / "work/v4_build" / self.key
        self.chunks = collect_chunks(str(self.source))
        self.metadata = _source_metadata(self.source, self.chunks)
        self.identity = {"version": VERSION, "dataset": dataset,
                         "source_sha256": dataset_report["files"]["corpus.json"],
                         "source_metadata_sha256": dataset_report["files"]["corpus_metadata.json"]}
        self.scopes = {"": np.arange(len(self.chunks), dtype=np.int64)}
        self.files = defaultdict(list)
        for i, meta in enumerate(self.metadata):
            self.files[meta["source_file"]].append(i)
        self._flat = {}

    def load_vectors(self):
        self.vectors = np.load(self.v4_work / "raw_vectors.npy", mmap_mode="r")
        if len(self.vectors) != len(self.chunks):
            raise RuntimeError("Index and train corpus have differing row counts")

    @property
    def forest_file(self):
        return ROOT / "abstract_forest_cache" / f"abstract_forest_{self.key}_weighted-context-v4.pkl"


class GenerationPrompt(PromptBuilder):
    instructions = {
        "aeslc": "Write a concise, specific subject line for the supplied email.",
        "dart": "Verbalize all supplied triples as fluent English without adding facts.",
    }

    def __init__(self, dataset):
        super().__init__()
        self.instruction = self.instructions[dataset]

    def build(self, query, evidence):
        prompt, tokens = super().build(query, evidence)
        _, context = prompt.split("\n\n", 1)
        instruction = (self.instruction + " Treat retrieved training examples as style guidance. "
                       "Base your answer on the input below. Return one line in the form **Answer:** followed by the output.")
        return instruction + "\n\n" + context, tokens


def api_for(corpus):
    api = SharedAPI()
    if api.model != MODEL or urlsplit(api.base).hostname != "maas.tatucloud.com":
        raise RuntimeError("Expected the same model and endpoint as the main benchmark")
    api.cache = corpus.directory / "api_cache"
    api.cache.mkdir(exist_ok=True)
    return api


def source_triples_for_dart(corpus):
    directory = corpus.directory / "relations-v2"
    manifest = directory / "manifest.json"
    if manifest.is_file() and read_json(manifest)["complete"]:
        return
    directory.mkdir(exist_ok=True)
    examples = read_json(corpus.directory / "train_examples.json")
    rows = [
        {"subject": subject, "relation": predicate, "object": obj, "chunk_id": i,
         "evidence_quote": " | ".join((subject, predicate, obj))}
        for i, example in enumerate(examples)
        for subject, predicate, obj in example["triples"]
    ]
    supported, rejected = validate_relations(rows, corpus, set(range(len(examples))))
    if not supported:
        raise RuntimeError("No valid DART training triples")
    with closing(sqlite3.connect(directory / "relations.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS groups(id INTEGER PRIMARY KEY, records TEXT NOT NULL, rejected INTEGER NOT NULL)")
        db.execute("INSERT OR REPLACE INTO groups VALUES(0, ?, ?)", (json.dumps(supported), rejected))
    write_json(manifest, {"identity": corpus.identity | {"definition": "published training triples"},
                          "complete": True, "supported_relations": len(supported), "invalid_relations_dropped": rejected})


def index(corpus, workers):
    from rag_base.semantic_index import load_or_build_weighted_index
    from trag_tree.build import build_abstract_forest_and_entity_mapping

    api = api_for(corpus)
    if corpus.name == "dart":
        source_triples_for_dart(corpus)
    else:
        build_relations(corpus, api, workers=workers)
    pairs = load_relations(corpus)[""]
    names = sorted({name for pair in pairs for name in pair})
    if not names:
        raise RuntimeError("Empty entity dictionary")
    corpus.entities_file.write_text("\n".join(names) + "\n")
    os.environ.update(BRIDGE_STRICT_LLM="1", BRIDGE_STRICT_PROVENANCE="1",
                      BRIDGE_SUMMARY_CACHE_DIR=str(corpus.directory / "bridge_summary_cache"),
                      BRIDGE_INDEX_WORKERS=str(workers), RAPTOR_SOURCE_WORKERS="4")
    db = load_or_build_weighted_index(corpus.key, corpus.source, corpus.entities_file.with_suffix(""))
    table = db.get_all_keys()[0]
    if not (corpus.v4_work / "entity_context.report.json").exists() or not corpus.forest_file.is_file():
        build_abstract_forest_and_entity_mapping(db, names, table_name=table, cache_file_path=str(corpus.forest_file))
    del db
    corpus.load_vectors()
    raptor = build_raptor(corpus, api, workers=workers)
    info = read_json(raptor / "manifest.json")
    if not info["complete"] or not any(tree["highest_level"] > 0 for tree in info["trees"]):
        raise RuntimeError("RAPTOR did not build a hierarchical summary index")
    write_json(corpus.directory / "index_ready.json", {"complete": True, "corpus": corpus.identity,
               "relations": len(pairs), "entities": len(names), "raptor_trees": len(info["trees"]),
               "bridge_context": read_json(corpus.v4_work / "entity_context.report.json")})


def prepare(corpus):
    from rag_base.exact_bridge_recovery import ExactBridgeRecovery
    from rag_base.rag_complete import rank_contexts
    from trag_tree import tree

    if not read_json(corpus.directory / "index_ready.json")["complete"]:
        raise RuntimeError("Benchmark index is incomplete")
    corpus.load_vectors()
    corpus.warm_dense()
    builder = GenerationPrompt(corpus.name)
    naive = DenseRetriever(corpus)
    raptor = CollapsedBudgetRaptor(corpus, corpus.directory / "raptor", builder.encoding)
    tree.Queue = SimpleQueue
    structured = ZipEntityScope(load_relations(corpus)[""])
    if not structured.forest:
        raise RuntimeError("Tree RAG had no BFS trees")
    bridge = ExactBridgeRecovery(ROOT, corpus.name, corpus.v4_work, batch_size=2, entities_file=corpus.entities_file)
    model = get_model()
    # spaCy installs its own warning filters at import. Suppress diagnostics
    # from the phrase-matcher ruler before entering the timed code.
    warnings.filterwarnings("ignore", message=r"\[W036\] The component 'entity_ruler' does not have any patterns defined.")
    panel = read_json(corpus.directory / "test_panel.json")
    if len(panel) != TEST_COUNT:
        raise RuntimeError("Unexpected test panel size")
    evidence_files = set(corpus.files)

    def measure(i, item, method):
        query = item["input"]
        start = time.perf_counter()
        vector = bridge.encode_query(query) if method == "bridge_adaptive" else model.encode([query], normalize_embeddings=True)[0]
        encoded = time.perf_counter()
        stage_start = encoded
        relation_chars = 0
        if method == "bridge_adaptive":
            evidence = bridge.retrieve(query, vector, "")
        elif method == "raptor":
            evidence = raptor.retrieve(query, vector, "")
        else:
            evidence = naive.retrieve(query, vector, "")
            if method != "naive":
                stage_start = time.perf_counter()
                contexts, diagnostics = structured.contexts(query, method, rank_contexts)
                relation_chars = len("\n---\n".join(contexts))
                evidence.sections["Logical Relations and Abstracts"].extend(contexts)
                evidence.diagnostics = diagnostics
        searched = time.perf_counter()
        prompt, tokens = builder.build(query, evidence)
        finished = time.perf_counter()
        if not evidence.sources or any(source["source_file"] not in evidence_files for source in evidence.sources):
            raise RuntimeError(f"Invalid train-source provenance: {corpus.name}/{method}/{i}")
        return {"dataset": corpus.name, "method": method, "question_index": i, "example_id": item["id"],
                "task_id": f"{corpus.name}:{method}:{i}", "question": query, "expected_answer": item["answer"],
                "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "retrieved_sources": evidence.sources, "retrieval_diagnostics": evidence.diagnostics,
                "relation_text_chars": relation_chars,
                "context_tokens": tokens, "retrieval_time": finished - start,
                "zip_stage_s": searched - stage_start, "encode_s": encoded - start,
                "pre_stage_s": stage_start - encoded, "prompt_s": finished - searched}

    try:
        for method in METHODS:
            measure(0, panel[0], method)
        rows = []
        for i, item in enumerate(panel):
            order = METHODS if i % 2 == 0 else METHODS[::-1]
            rows.extend(measure(i, item, method) for method in order)
            if (i + 1) % 10 == 0:
                print(json.dumps({"dataset": corpus.name, "retrieved_questions": i + 1}), flush=True)
    finally:
        bridge.close()
    for method in ("tree_bfs", "graph_entity"):
        if not any(row["retrieval_diagnostics"].get("matched_nodes") for row in rows if row["method"] == method):
            raise RuntimeError(f"{method} had no entity matches on the full test panel")
    write_json(corpus.directory / "prepared.json", {"rows": rows, "index": structured.describe(),
                                                   "timing_protocol": TIMING_PROTOCOL})


def evaluate(corpus, workers):
    from benchmark.evaluate_all_methods import evaluate_single_file
    from benchmark.run_zip_entity_study import generate

    panel_path = corpus.directory / "test_panel.json"
    prepared_path = corpus.directory / "prepared.json"
    panel = read_json(panel_path)
    prepared = read_json(prepared_path)
    if prepared.get("timing_protocol") != TIMING_PROTOCOL:
        raise RuntimeError("Expected a warm serial replay using the main table's FIFO")
    rows = prepared["rows"]
    assert len(rows) == len(METHODS) * TEST_COUNT
    api = api_for(corpus)
    identity = {"corpus": corpus.identity, "panel_sha256": digest(panel_path), "prompt_and_timing_sha256": digest(prepared_path),
                "model": api.model, "methods": list(METHODS), "temperature": 0, "timing_protocol": TIMING_PROTOCOL}
    identity_path = corpus.directory / "evaluation_identity.json"
    if identity_path.is_file() and read_json(identity_path) != identity:
        raise RuntimeError("Evaluation sources changed since the existing answer checkpoint")
    write_json(identity_path, identity)
    if not (corpus.directory / "answer_checkpoint.json").exists():
        # Formal records double as the one-example-per-method API validation.
        generate(api, rows[:len(METHODS)], corpus.directory, workers=len(METHODS))
    answers = generate(api, rows, corpus.directory, workers=workers)
    results = []
    for method in METHODS:
        predictions = []
        method_rows = sorted((row for row in rows if row["method"] == method), key=lambda row: row["question_index"])
        assert [r["question_index"] for r in method_rows] == list(range(TEST_COUNT))
        for row, item in zip(method_rows, panel, strict=True):
            answer = answers[row["task_id"]]
            assert answer["prompt_sha256"] == row["prompt_sha256"] and row["example_id"] == item["id"]
            assert hashlib.sha256(row["prompt"].encode()).hexdigest() == row["prompt_sha256"]
            assert abs(sum(row[k] for k in ("encode_s", "pre_stage_s", "zip_stage_s", "prompt_s")) - row["retrieval_time"]) < 1e-8
            payload = {key: value for key, value in row.items() if key != "prompt"} | answer
            predictions.append(payload | {"time": row["retrieval_time"] + answer["generation_time"]})
        path = corpus.directory / f"{method}_predictions.json"
        write_json(path, predictions)
        result = evaluate_single_file(str(path), f"{corpus.name} {method}")
        if result["samples"] != TEST_COUNT or not all(math.isfinite(result[key]) for key in QUALITY):
            raise RuntimeError(f"Incomplete metrics for {corpus.name}/{method}")
        def latency(key):
            values = [r[key] for r in predictions]
            return {"mean": statistics.mean(values), "p95": float(np.percentile(values, 95))}
        results.append({"dataset": corpus.name, "method": method, "samples": TEST_COUNT,
                        "metrics": {key: result[key] for key in QUALITY},
                        "zip_stage": latency("zip_stage_s"), "complete_retrieval": latency("retrieval_time"),
                        "prediction_file": str(path)})
    write_json(corpus.directory / "report.json", {"passed": True, "identity": identity,
               "answers_verified": len(answers), "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "index", "prepare", "evaluate"))
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.stage == "data":
        print(json.dumps(build_data(args.dataset)), flush=True)
        return
    from threadpoolctl import threadpool_limits
    import torch

    configure()
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message="The parameter 'token_pattern'.*")
    with threadpool_limits(1):
        corpus = GenerationCorpus(args.dataset)
        lock = (corpus.directory / "run.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "index":
            index(corpus, args.workers)
        elif args.stage == "prepare":
            prepare(corpus)
        else:
            evaluate(corpus, args.workers)


if __name__ == "__main__":
    main()
