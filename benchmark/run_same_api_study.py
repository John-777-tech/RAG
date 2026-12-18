"""Resume all five paired 100-Q comparisons with durable progress and retries."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
RUN = ROOT / "work/same_api_100"
OUTPUT = PROJECT / "outputs/same-api-100"
ACTIVE = PROJECT / "work/ACTIVE_SAME_API_RUN.json"
METHODS = ["naive", "raptor", "tree", "graph", "bridge"]
child = None


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def progress(state):
    counts = {}
    for dataset in ("aalcr", "medqa"):
        counts[dataset] = {}
        for method in METHODS:
            p = ROOT / f"benchmark/results/same_api_100/{dataset}_{method}_100_same-api-100-v1.json"
            counts[dataset][method] = len(read(p)) if p.exists() else 0
    state["answer_progress"] = counts
    state["index_progress"] = {}
    for dataset in ("aalcr", "medqa"):
        directory = RUN / "indexes" / dataset
        relation = directory / "relations-v2/relations.sqlite"
        row = {"raptor_source_trees_saved": len(list((directory / "raptor").glob("*/complete.json")))}
        if relation.is_file():
            with sqlite3.connect(f"file:{relation}?mode=ro", uri=True, timeout=2) as db:
                row["relation_groups_saved"] = db.execute("SELECT count(*) FROM groups").fetchone()[0]
        state["index_progress"][dataset] = row
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    write(ACTIVE, state)
    lines = ["# 同 DeepSeek API 百题对照实验", "", f"状态：{state['stage']}。",
             "", "五种方法使用相同 API、相同题目、统一 Prompt 约束和完整检索计时。旧 baseline、旧 Ours 结果均保留。",
             "", "| 数据集 | Naive | RAPTOR | Tree | Graph | Bridge |", "|---|---:|---:|---:|---:|---:|"]
    for dataset, row in counts.items():
        lines.append("| " + dataset + " | " + " | ".join(f"{row[m]}/100" for m in METHODS) + " |")
    lines += ["", "当前索引进度：", "", "```json", json.dumps(state["index_progress"], ensure_ascii=False, indent=2), "```", "",
              "Tree/Graph 共用全量源文本关系抽取，RAPTOR 使用独立 UMAP/GMM 摘要树；Ours 复用原 v4 索引。",
              "Tree/Graph 是明确披露的源关系复现版本。RAPTOR 对超长原 Chunk 分窗，保留原 Chunk ID 与来源跨度。",
              "检索时间覆盖 Query 向量编码、检索和 Prompt 拼装，排除建索引与生成；正式主表采用相同的预热串行检索回放，另列问答并发计时。",
              "未完成的组合不发布最终指标；成功预测与索引已逐步保存，可恢复。"]
    if state.get("error"):
        lines += ["", "错误：" + state["error"]]
    (OUTPUT / "run-status.md").write_text("\n".join(lines) + "\n")


def stop(signum, frame):
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
    raise SystemExit(128 + signum)


def main():
    global child
    os.chdir(ROOT)
    RUN.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "study.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    state = {"objective": "All five methods, paired AA100/Med100, same DeepSeek API, full source indexes, unified timing",
             "root": str(ROOT), "output_dir": str(OUTPUT), "pid": os.getpid(), "passed": False,
             "requested_samples_per_dataset": 100, "requested_methods": METHODS, "tests_passed": 39,
             "index_workers": 64, "query_workers": 8,
             "stage": "starting", "started_at": datetime.now(timezone.utc).isoformat(),
             "log": str(RUN / "study.log")}
    source_files = ["benchmark/run_same_api_100.py", "benchmark/run_same_api_study.py", "benchmark/same_api_common.py",
                    "benchmark/same_api_graph.py", "benchmark/same_api_raptor.py", "benchmark/source_windows.py"]
    sources = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_files}
    write(RUN / "study_source_hashes.json", sources)
    phases = [("ready_methods", ["naive", "bridge"]), ("relation_methods", ["tree", "graph"]), ("raptor", ["raptor"])]
    try:
        gate = read(RUN / "smoke_report.json")["metadata"]
        if not gate["passed"] or gate.get("protocol_revision") != "source-windows-2" or set(gate["methods"]) != set(METHODS):
            raise RuntimeError("All-five revised smoke test must pass")
        for phase, methods in phases:
            state["stage"] = phase
            for attempt in range(1, 4):
                state["phase_attempt"] = attempt
                cmd = [sys.executable, "benchmark/run_same_api_100.py", "--stage", "full", "--datasets", "aalcr", "medqa",
                       "--methods", *methods, "--samples", "100", "--workers", "8", "--index-workers", "64", "--seed", "42"]
                print(f"Study phase {phase}, attempt {attempt}: {' '.join(methods)}", flush=True)
                child = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
                state["child_pid"] = child.pid
                while child.poll() is None:
                    progress(state)
                    time.sleep(15)
                if child.returncode == 0:
                    break
                if attempt == 3:
                    raise RuntimeError(f"Phase {phase} failed after three checkpointed attempts")
                print(f"Phase {phase} exited {child.returncode}; resuming successful checkpoints", flush=True)
                time.sleep(10)
        report = read(RUN / "full_report.json")
        rows = report["results"]
        if {(r["dataset"], r["method"]) for r in rows} != {(d,m) for d in ("aalcr", "medqa") for m in METHODS}:
            raise RuntimeError("Expected ten complete method/dataset combinations")
        for dataset in ("aalcr", "medqa"):
            cohorts = []
            for row in rows:
                if row["dataset"] != dataset:
                    continue
                predictions = read(ROOT / row["prediction_file"])
                if row["samples"] != 100 or len(predictions) != 100 or any(r.get("error") or not r["answer"].strip() for r in predictions):
                    raise RuntimeError("Incomplete hundred-question results")
                cohorts.append([r["question"] for r in predictions])
            if any(cohort != cohorts[0] for cohort in cohorts):
                raise RuntimeError("Methods used different question cohorts")
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != value for name,value in sources.items()):
            raise RuntimeError("Study source changed during execution")
        report["metadata"].update(methods=METHODS, phases=[p for p,_ in phases], passed=True,
                                  study_started_at=state["started_at"], source_hashes=sources,
                                  index_worker_history=[32,64],
                                  index_worker_note="Offline index requests resumed from checkpoints with 64 workers; RPM480, answer workers8 and serial retrieval workers1 unchanged")
        write(RUN / "full_report.json", report)
        state.update(stage="all_results_complete", passed=True, child_pid=None,
                     finished_at=datetime.now(timezone.utc).isoformat())
        progress(state)
        print("All ten paired 100-question combinations complete", flush=True)
    except BaseException as error:
        state.update(stage="failed", error=type(error).__name__ + ": " + str(error), child_pid=None)
        progress(state)
        raise


if __name__ == "__main__":
    main()
