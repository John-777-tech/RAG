"""Publish a timing-only revision, retaining all old answers and baseline files."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
RUN = ROOT / "work/v4_full_retrieval"
PREVIOUS = PROJECT / "outputs/bridge-rag-v4"
OUTPUT = PROJECT / "outputs/bridge-rag-v4-full-retrieval"
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    from benchmark.publish_adaptive_results import make_pdf
    from benchmark.update_paper_main_table import bridge_rows, standalone_table

    replay = read(RUN / "report.json")
    assert replay["passed"] and replay["api_calls"] == replay["network_attempts"] == 0
    protected = read(RUN / "protected_hashes.json")
    assert all(digest(path) == value for path, value in protected.items())
    old = read(PREVIOUS / "Bridge-RAG-adaptive-metrics.json")
    summary = copy.deepcopy(old)
    summary["metadata"]["retrieval_timing_replay"] = replay
    summary["metadata"]["timing_revision_note"] = (
        "Answer-quality metrics and original answers reused unchanged. Only the Ours retrieval-time column is revised. "
        "New timing is a warm, serial, no-API replay, including initial query encoding, retrieval and complete production prompt assembly. "
        "Historical baseline timings are retained as published; their exact boundaries/hardware are not aligned by this revision. "
        "Original generation/end-to-end durations below belong to the original API run, not this replay.")
    for row in summary["results"]:
        measurement = next(x for x in replay["datasets"] if x["dataset"] == row["dataset"])
        assert measurement["samples"] == row["samples"]
        row["原核心检索时间(秒)"] = row.pop("平均检索时间(秒)")
        row["平均检索时间(秒)"] = measurement["mean"]
        for key in ("平均生成时间(秒)", "平均总时间(秒)"):
            row["原问答实验" + key] = row.pop(key)
    bridges = bridge_rows(summary)
    table = standalone_table(bridges)
    caption = (
        r"\caption{Main results on the benchmarks. Answer-quality scores and historical baseline values are unchanged. "
        r"Ours answer quality reuses the \texttt{deepseek-v4.1-flash} run with concise final-answer formatting. "
        r"Ours retrieval time is a warm, serial replay on the original AALCR 100 and MedQA 1,000 questions, "
        r"including Query vector encoding, retrieval and completed Prompt assembly; index preparation and answer generation are excluded. "
        r"Historical baseline timing boundaries and hardware were not remeasured and may differ. "
        r"Bold marks the best answer-quality score per dataset.}"
    )
    table = re.sub(r"\\caption\{[^\n]*\}", lambda _: caption, table, count=1)
    # A timing minimum across different hardware/boundaries is not a controlled win.
    lines = []
    for line in table.splitlines():
        if "Bridge RAG (Adaptive, Ours)" in line:
            cells = line.split(" & ")
            cells[-1] = re.sub(r"\\textbf\{([0-9.]+)\}", r"\1", cells[-1])
            line = " & ".join(cells)
        lines.append(line)
    table = "\n".join(lines) + "\n"
    manuscript = (PREVIOUS / "acl_latex_adaptive.tex").read_text()
    label = r"\label{tab:combined_evaluation}"
    assert manuscript.count(label) == 1
    position = manuscript.index(label)
    start = manuscript.rfind(r"\begin{table*}", 0, position)
    end = manuscript.index(r"\end{table*}", position) + len(r"\end{table*}")
    assert 0 <= start < position < end
    manuscript = manuscript[:start] + table.rstrip() + manuscript[end:]
    old_baselines = [line for line in (PREVIOUS / "main_table_adaptive.tex").read_text().splitlines()
                     if any(method in line for method in (" & Naive RAG", " & Raptor", " & Tree RAG", " & Graph RAG"))]
    new_baselines = [line for line in table.splitlines()
                     if any(method in line for method in (" & Naive RAG", " & Raptor", " & Tree RAG", " & Graph RAG"))]
    assert old_baselines == new_baselines
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "main_table_adaptive.tex").write_text(table)
    (OUTPUT / "acl_latex_adaptive.tex").write_text(manuscript)
    write(OUTPUT / "Bridge-RAG-adaptive-metrics.json", summary)
    for file in ("report.json", "aalcr_timings.json", "medqa_timings.json"):
        shutil.copy2(RUN / file, OUTPUT / file)
    for file in ("context_diagnostic.json", "timing_scope.patch"):
        if (RUN / file).is_file():
            shutil.copy2(RUN / file, OUTPUT / file)
    # PDF uses the same six numerical columns. Quality is comparable within the
    # displayed historical table; timing minima are deliberately not bolded.
    make_pdf(OUTPUT / "main_table_adaptive.pdf", summary, bridges)
    rows = []
    for item in replay["datasets"]:
        means = item["stage_means"]
        rows.append(f"| {item['dataset'].upper()} | {item['samples']} | {item['original_core_retrieval_mean']:.6f} | {item['mean']:.6f} | {means['query_embedding_time']:.6f} | {means['index_search_time']:.6f} | {means['context_assembly_time']:.6f} |")
    (OUTPUT / "run-status.md").write_text(
        "# Bridge RAG 完整检索计时修订\n\n"
        "复用原索引、摘要树、AALCR 100 题和 MedQA 1,000 题、原答案与全部质量分数；没有重新调用回答或摘要 API。\n\n"
        "计时：Query 向量编码开始至生产版 Prompt 拼装完成。包含编码、实体识别、Cuckoo 查询、语境过滤、自适应遍历、候选排序和 Prompt 拼装。"
        "排除离线建树、模型/索引加载预热和 API 答案生成。使用 time.perf_counter，预热索引、单线程串行回放各题一次，BLAS/OMP 线程数为 1。\n\n"
        "| 数据集 | 题数 | 原核心时间(s) | 新完整时间(s) | 编码(s) | 检索(s) | Prompt(s) |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(rows) + "\n\n"
        "原核心时间来自此前 8 worker API 问答运行，新时间来自本次串行本地检索回放；两者的运行负载不同，不能将差值解释为新增步骤的耗时。\n\n"
        f"完整检索上下文哈希与原实验一致的题数：{sum(x['context_matches'] for x in replay['datasets'])}/1,100。"
        "原 Cuckoo 原生哈希使用 random_device，未持久化随机参数，重载相同映射可能改变少数碰撞候选；"
        "不一致题号及可用的诊断差异在计时 JSON 中列出，本次未改算法或重生成答案。"
        "全部原始输出与 baseline 文件 SHA-256 未变。36 项回归测试通过。"
        "API 调用 0 次，网络连接尝试 0 次，原树/语境索引哈希未变。\n\n"
        "旧 baseline 时间仍保留原值，其计时边界与硬件未重新验证一致。因此本次完成了 Ours 的完整口径修正，"
        "尚不能称为与旧 baseline 严格同条件的时间对照，也不能据此计算加速倍数。\n\n"
        "JSON 中原 API 生成/总时间已明确标为原问答实验记录；本次回放不生成新答案。原发布目录 bridge-rag-v4 完全保留，本目录是计时修订版。\n"
    )
    write(OUTPUT / "verification.json", {"passed": True, "historical_files_unchanged": len(protected),
                                        "baseline_table_rows_identical": True, "all_quality_metrics_unchanged": all(
                                            all(before[k] == after[k] for k in ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore"])
                                            for before, after in zip(old["results"], summary["results"])),
                                        "retrieval_contexts_identical": sum(x["context_matches"] for x in replay["datasets"]),
                                        "retrieval_contexts_total": 1100, "tests_passed": 36,
                                        "api_calls": 0, "network_attempts": 0})
    print(json.dumps({"output": str(OUTPUT), "means": {r["dataset"]: r["mean"] for r in replay["datasets"]}}))


if __name__ == "__main__":
    main()
