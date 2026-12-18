"""Measure reference-token availability offline, after freezing all V7 prompts."""

from statistics import mean

from benchmark.run_bridge_evidence_groups import OUT, V6, control_context
from benchmark.run_bridge_coverage import DATASETS, GENERATION, ROOT
from benchmark.same_api_common import read_json, write_json
from rag_base.bridge_coverage import HEADING, terms


def measure(dataset):
    root = ROOT / "extracted_data"
    if dataset in GENERATION:
        meta = ROOT / "work/generation_benchmarks_100" / dataset / "corpus_metadata.json"
    else:
        meta = root / ("lcr_chunks_metadata.json" if dataset == "aalcr" else "medqa_textbook/medqa_chunks_metadata.json")
    files = read_json(meta)["file_chunks_map"]
    chunks = [chunk.strip() for name, group in files.items() if not name.startswith("__") for chunk in group]
    old = read_json(V6 / dataset / "prepared.json")["rows"]
    new = read_json(OUT / dataset / "prepared.json")
    records = []
    for row, prior in zip(new, old, strict=True):
        assert row["candidate_ids"] == prior["candidate_ids"] and row["question"] == prior["question"]
        q = row["question"]
        target = terms(row["expected_answer"]) - terms(q)
        if not target:
            continue
        before = control_context(prior["repaired"], q)
        before = "\n".join(line for line in before.removeprefix(HEADING).splitlines()
                           if not line.startswith("[Chunk C"))
        present = {}
        for name, body in (("pool", "\n".join(chunks[i] for i in row["candidate_ids"])),
                           ("v6", before), ("v7", "\n".join(chunks[i] for i in row["sources"]))):
            matched = target & terms(body)
            present[name] = len(matched) / len(target)
        assert present["v7"] <= present["pool"]
        records.append({"question_index": row["question_index"], **present})
    return {"eligible": len(records), "mean": {k: mean(r[k] for r in records) for k in ("pool", "v6", "v7")},
            "zero_overlap": {k: sum(not r[k] for r in records) for k in ("pool", "v6", "v7")}, "rows": records}


if __name__ == "__main__":
    write_json(OUT / "pool_audit.json", {d: measure(d) for d in DATASETS})
