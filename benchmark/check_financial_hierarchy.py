"""Rebuild the formerly failing financial subtree from the full vector cache."""
import ast
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["BRIDGE_STRICT_LLM"] = "1"
os.environ["BRIDGE_SUMMARY_CACHE_DIR"] = str(ROOT / "work/optimized_run/summary_cache")
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from rag_base.bridge_enhancements import BRIDGE_INDEX_VERSION
from rag_base.build_index import load_vec_db, generate_abstract_with_llm
from trag_tree.build import get_all_abstracts_from_vec_db
from trag_tree.abstract_node import AbstractNode
from trag_tree.abstract_tree import AbstractTree
from trag_tree import hash as cuckoo_hash


def main():
    os.chdir(ROOT)
    identity = hashlib.sha256((os.environ["BASE_URL"] + os.environ["MODEL_NAME"] + BRIDGE_INDEX_VERSION).encode()).hexdigest()[:10]
    key = f"aalcr_full_{identity}_{BRIDGE_INDEX_VERSION}"
    if not (ROOT / "vec_db_cache" / f"{key}.db").exists():
        raise RuntimeError("Completed full AA-LCR vector cache is required")
    db = load_vec_db(key, str(ROOT / "extracted_data/lcr_chunks.txt"))
    metadata = get_all_abstracts_from_vec_db(db, db.get_all_keys()[0])
    target = "co_dc_eq_history/Equinix Q1 2024 Press Release and Financials.txt"
    matched = [row for row in metadata if row.get("source_file", "").endswith(target)]
    if not matched:
        raise RuntimeError("Formerly failing financial document was not found")
    leaves = [AbstractNode(
        int(row["pair_id"]), row.get("content", row.get("title", "")),
        ast.literal_eval(row["chunk_ids"]),
    ) for row in matched]
    tree = AbstractTree(leaves, use_llm=True, branching_factor=5, summary_fn=lambda contents: generate_abstract_with_llm(contents, model_name=os.environ["MODEL_NAME"], summary_kind="internal"))
    internal = [node for node in tree.get_all_nodes().values() if node.is_internal]
    addresses = [node.pair_id for node in internal]
    cuckoo_hash.rebuild_cuckoo_filter({"financial_regression": addresses})
    if cuckoo_hash.cuckoo_lookup_pair_ids("financial_regression") != addresses:
        raise RuntimeError("Internal address round-trip failed")
    report = {
        "passed": True, "document": target, "leaf_abstracts": len(leaves),
        "internal_abstracts": len(internal), "root_level": tree.root.level,
        "largest_internal_word_count": max(len(node.content.split()) for node in internal),
        "signed_64_bit_address_round_trip": True,
        "internal_summary_policy": "bounded-180-v1",
    }
    output = ROOT / "work/optimized_run/financial_hierarchy_regression.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
