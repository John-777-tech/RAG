"""Report the uncapped-root Tree replay alongside the archived Tree rows."""

import json
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT.parents[2] / "outputs"
OUT = OUTPUTS / "bridge-tree-unlimited-roots"
DATASETS = ("aalcr", "medqa", "aeslc", "dart")
QUALITY = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore")


def read(path):
    return json.loads(path.read_text())


def archived(dataset):
    if dataset == "aalcr":
        source = read(OUTPUTS / "bridge-aalcr-global-evaluation/report.json")
        row = next(r for r in source["results"] if r["method"] == "tree_bfs")
        stage = row["stage_mean_seconds"]
        return source["index"], row["metrics"], stage["entity_stage_s"], sum(
            stage[k] for k in ("encode_s", "dense_s", "entity_stage_s", "prompt_s"))
    if dataset == "medqa":
        source = read(OUTPUTS / "bridge-zip-entity-comparison/comparison_results.json")
        row = next(r for r in source["rows"] if r["dataset"] == "medqa" and r["method"] == "tree_bfs")
        stage = read(OUTPUTS / "bridge-paper-timing-remeasurement/结果汇总.json")["medqa"]["remeasured"]["tree_bfs"]
        return source["zip_study"]["index"]["medqa"][""], row["metrics"], stage["zip_stage_s"]["mean"], stage["full_retrieval_s"]["mean"]
    source = ROOT / "work/generation_benchmarks_100" / dataset
    row = next(r for r in read(source / "report.json")["results"] if r["method"] == "tree_bfs")
    return read(source / "prepared.json")["index"], row["metrics"], row["zip_stage"]["mean"], row["complete_retrieval"]["mean"]


def main():
    results = {}
    checked_files = {}
    controls = read(OUT / "same_engine_root_limit_smoke.json")
    for dataset in DATASETS:
        folder = OUT / dataset
        latest = read(folder / "report.json")
        old_index, old_metrics, old_stage, old_full = archived(dataset)
        smoke = read(folder / "smoke.json")
        prepared = read(folder / "prepared.json")
        answers = read(folder / "answer_checkpoint.json")
        assert len(answers) == len(prepared["rows"]) == latest["samples"] == 100
        assert all(v["response_model"] == v["model"] == latest["model"] for v in answers.values())
        assert old_index["entity_names"] == latest["index"]["entity_names"]
        for row in prepared["rows"]:
            key = row["task_id"]
            assert answers[key]["prompt_sha256"] == sha256(row["prompt"].encode()).hexdigest() == row["prompt_sha256"]
        for path, digest in prepared["protected"].items():
            if path in checked_files:
                assert checked_files[path] == digest
            else:
                assert sha256(Path(path).read_bytes()).hexdigest() == digest
                checked_files[path] = digest
        results[dataset] = {
            "previous_tree": {"index": old_index | {"coverage": old_index["tree_unique_nodes"] / old_index["entity_names"]},
                              "metrics": {key: old_metrics[key] for key in QUALITY},
                              "zip_stage_mean_s": old_stage, "complete_retrieval_mean_s": old_full},
            "retest": latest,
            "five_question_smoke": {key: value for key, value in smoke.items() if key != "samples"},
            "five_question_root_limit_control": controls[dataset],
            "quality_delta": {key: latest["metrics"][key] - old_metrics[key] for key in QUALITY},
            "questions_without_factual_passages_in_prompt": sum(
                "\n[Factual Evidence]\n(none)\n" in row["prompt"] for row in prepared["rows"]),
        }
    report = {
        "scope": "Tree RAG only; previous results preserved",
        "model": "deepseek-v4.1-flash",
        "samples_per_dataset": 100,
        "root_policy": "All candidate roots in the original seed-42 order, until the original 2,000,000-node budget.",
        "timing": "Warm serial wall clock. ZIP-stage starts after the initial dense retrieval; ends after relationship reranking.",
        "implementation": "Compact per-root FIFO trees, one entity recognition pass per query, shared FIFO scan for query "
                          "entities, and one encoding per identical context within a question. The reported times reflect "
                          "this execution and the expanded forest; the archived implementation repeats work.",
        "protected_files_verified": len(checked_files),
        "results": results,
    }
    path = OUT / "Tree_RAG_Unlimited_Roots_Results.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
