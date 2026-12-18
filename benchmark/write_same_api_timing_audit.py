"""Summarize the read-only timing replay and its experimental limitations."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
OUTPUT = PROJECT / "outputs/bridge-timing-audit"
METHODS = {
    "naive": "Naive（精确 FAISS）",
    "raptor": "RAPTOR（按文件建树，各层合并检索）",
    "tree": "Tree（HNSW + 有限扩展）",
    "graph": "Graph（HNSW + 双向有限扩展）",
    "recovery": "Bridge RAG（独立窗口恢复版）",
}


def main():
    replay = json.loads((OUTPUT / "replay_100.json").read_text())
    assert replay["passed"] and replay["api_calls"] == 0
    assert {row["dataset"] for row in replay["datasets"]} == {"aalcr", "medqa"}
    rows = []
    for dataset in replay["datasets"]:
        for name, method in dataset["methods"].items():
            assert dataset["samples"] == 100
            stages = [f"{method[stage]['mean'] * 1000:.2f}" for stage in ("encode", "search", "prompt", "total")]
            ann = f"{method['ann']['mean'] * 1000:.2f}" if method["ann_calls"] else "—"
            previous = method["historical_serial"]
            historical = f"{previous['mean'] * 1000:.2f}" if previous else "—"
            rows.append("| " + " | ".join([
                dataset["dataset"].upper(), METHODS[name], historical, *stages, ann,
                f"{method['total']['p95'] * 1000:.2f}", str(method["prompt_matches_answer_run"]) + "/100",
            ]) + " |")

    def code(label, file, line):
        return f"[{label}]({ROOT / file}:{line})"

    lookup = []
    for dataset in replay["datasets"]:
        timings = dataset["bridge_entity_lookup_only"]
        lookup.append(f"{dataset['dataset'].upper()} 识别实体平均 {timings['recognize']['mean'] * 1000:.2f} ms，"
                      f"原生 Cuckoo 查询平均 {timings['cuckoo']['mean'] * 1000:.2f} ms，"
                      f"平均识别 {timings['mean_entities']:.1f} 个实体")
    repeat = json.loads((OUTPUT / "replay_100_repeat_orders.json").read_text())
    assert repeat["passed"]
    medqa = repeat["datasets"][0]
    assert medqa["dataset"] == "medqa" and medqa["samples"] == 100
    order_context = [
        "## MedQA 预热和运行顺序复核",
        "",
        "独立进程重建索引。第一遍交错回放在每种方法的 3 道题预热之后，随后在同一组已用过的索引上跑方法连续回放和再次交错回放。"
        "三遍使用相同的题目、模型和索引，均为串行。这能检验对预热和运行顺序的敏感性，无法从中还原历史运行时的系统状态。",
        "",
        "| 方法 | 第一遍交错 ms | 每种方法连续 ms | 再次交错 ms |",
        "|---|---:|---:|---:|",
    ]
    for name, label in METHODS.items():
        totals = [medqa["methods"][name]["total"]["mean"]]
        totals.extend(medqa["warm_order_check"][order][name]["total"]["mean"] for order in ("contiguous", "alternated"))
        order_context.append("| " + " | ".join([label, *[f"{value * 1000:.2f}" for value in totals]]) + " |")
    order_context.extend([
        "",
        "连续回放更接近旧同 API 表采用的连续串行模式。Tree 和 Graph 的毫秒值对访问状态较敏感，"
        "而稳定预热后的结果仍远低于论文的秒级值。预热和顺序的影响需要在每个结果中注明，井然的对照还需固定索引常驻和机器负载。",
        "",
    ])
    manuscript = PROJECT / "work/paper_source_2603.26668/latex/acl_latex.tex"

    report = [
        "# Bridge RAG 同 API 实验计时审计",
        "",
        "毫秒级计时可以复现，所测对象是整题向量驱动的 HNSW 实体关系实现。它与补充材料逐实体检索的流程不同，不能当作论文秒级数字的同实现复现。",
        "",
        "## 同轮串行回放",
        "",
        "AALCR 和 MedQA 各使用既有 100 题，同机、单线程、预热、轮换方法顺序。每次重新编码整题、检索并拼装 Prompt，排除模型和索引加载、建索引及答案生成。"
        "HNSW 以已保存的实体向量原样重建，离线不再抽取关系或计算实体向量。AALCR 采用数据集提供的文档集合范围，MedQA 使用全部教材。",
        "",
        "| 数据集 | 方法 | 原同 API 均值 ms | 编码 ms | 搜索 ms | Prompt ms | 完整均值 ms | 其中 HNSW ms | 完整 p95 ms | 与原问答 Prompt 一致 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "搜索含 HNSW、邻域扩展、相关性打分和证据组装。HNSW 是其中一项，不能加到总时间上。"
        "旧问答实验的 8 worker 阶段时间与单线程回放独立。原回放仅保留均值和分位数，本次逐题保存各个阶段和 Prompt 校验。",
        "",
        *order_context,
        "## 实现与计时发现",
        "",
        "1. **Tree 和 Graph 用同一个预建 HNSW。** 每题以整题向量取 5 个实体入口，再在各自邻接结构上扩展 3 跳，"
        "访问集合最多 128 个实体。HNSW 内部访问和打分的邻居不受这个集合上限的直接约束。"
        f"图沿双向邻接扩展，树的全量 BFS 用于离线建 spanning forest。{code('结构检索', 'benchmark/same_api_graph.py', 164)}",
        "",
        "2. **新旧 Tree RAG 的查找方式不同。** 原 ZIP 的方法 1 先用 spaCy 识别实体，再对每个实体做 BFS。方法 8/9 对识别出的每个实体走 "
        "TF-IDF 与 sklearn 最近邻。两条旧路径还会重编码 Query 和召回的实体上下文。"
        f"论文 [Baseline]({manuscript}:325) 描述 ANN，[比较和复杂度]({manuscript}:393) 又描述全树 BFS。"
        f"现在的毫秒时间不适合用于验证论文相对全树 BFS 的提速倍数。{code('逐实体查询', 'entity/ruler.py', 50)}",
        "",
        "3. **原 ZIP 存在计时边界和并发问题。** 原始 \x60rag_base/rag_complete.py:801–832,877–878\x60 记录实体检索和重排，"
        "排除了之前的向量查询和之后的 Prompt 拼装。计时变量由模块全局共享，\x60benchmark/run_benchmark.py:275–283,443,538\x60 的并发入口在流式答案结束后取值，"
        "有读到其他题耗时的风险。没有拿到论文旧表的执行命令及逐题日志，因此不能确认旧表用的是哪条路径或是否受竞态影响。"
        f"新版代码用每题本地变量并包含完整三段。{code('新版串行计时', 'benchmark/run_same_api_100.py', 136)}",
        "",
        "4. **Naive 和 RAPTOR 也需要注明确切实现。** Naive 对范围内 Chunk 做精确 FAISS，"
        "RAPTOR 按文件建树后把各层节点铺平到一个范围内做一次精确检索。Tree/Graph 的 top-k=3 指事实 Chunk，另有最多 24 条关系证据。"
        f"这些差异影响在线工作量。{code('Naive', 'benchmark/same_api_common.py', 98)} · "
        f"{code('RAPTOR', 'benchmark/same_api_raptor.py', 205)} · {code('关系引文', 'benchmark/same_api_graph.py', 225)}",
        "",
        "5. **Bridge 实体定位只是检索的一小段。** 单独探针测得 " + "，".join(lookup) + "。"
        "探针计原生桶返回地址，未计文档范围过滤、局部窗口编码、指纹门控、遍历及重排，不能与 HNSW 直接解读为同一查找任务。",
        "",
        "6. **可复核性。** 首轮四个 baseline 的 800 个 Prompt 与各自问答记录一致，Tree/Graph 未触发 Naive 回退。"
        "Bridge 的 MedQA 100 题有少量 Prompt 与上一轮生成不一致。原生 Cuckoo 重载已有可重复记录的候选变化，"
        "因此这次 Bridge 时间不能用来给旧答案做逐题配对。新版 Tree/Graph 的矩阵打分在这台机器上打印过浮点告警，"
        "存档中所有八组 baseline 返回的相似度均有限，复核回放也检查了返回分数。该检查不等同于逐个候选的数值审查。",
        "",
        "## 实验解释",
        "",
        "正式比较应分别标明 Tree（HNSW 有限扩展）和 Tree（实体识别 + BFS）。前者与 Graph 可作为已索引的系统对照。"
        "若要检验 Cuckoo 替换实体查找本身的提速，需要固定语料、识别出的实体、树和返回证据，在相同输入上测查找耗时，并验证结果一致。"
        "若要复现旧论文整表，还需核实旧表实际入口、数据和线程配置，再用每题独立计时重放。",
        "",
        f"审计期间 API 请求数为 0，核对 {replay['preserved_historical_files']} 个历史文件的哈希一致。",
    ]
    (OUTPUT / "timing_review.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
