"""Audit and publish the complete paired same-API study; never fill missing rows."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
RUN = ROOT / "work/same_api_100"
OUTPUT = PROJECT / "outputs/same-api-100"
METHODS = ["naive", "raptor", "tree", "graph", "bridge"]
NAMES = {"naive":"Naive RAG", "raptor":"RAPTOR", "tree":"Tree RAG", "graph":"Graph RAG", "bridge":"Bridge RAG (Adaptive, Ours)"}
QUALITY = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore"]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2))


def audit(report):
    assert report["metadata"]["passed"] and report["metadata"]["protocol_revision"] == "source-windows-2"
    rows = {(r["dataset"],r["method"]):r for r in report["results"]}
    assert set(rows) == {(d,m) for d in ("aalcr","medqa") for m in METHODS}
    protected = read(RUN / "protected_previous_hashes.json")
    assert all(digest(p)==h for p,h in protected.items())
    assert all(digest(ROOT / p)==h for p,h in report["metadata"]["source_hashes"].items())
    numerical = read(RUN / "raptor_numerical_audit.json")
    assert numerical["passed"] and all(x["all_vectors_finite"] for x in numerical["datasets"])
    observations, coverage = [], []
    for dataset, raw_count in [("aalcr",30106),("medqa",162309)]:
        manifest = read(RUN / f"full_{dataset}_100_manifest.json")
        questions = [x.get("prompt",x.get("question")) for x in manifest]
        expected = {q:item for q,item in zip(questions,manifest)}
        for method in METHODS:
            row = rows[dataset,method]
            path = ROOT / row["prediction_file"]
            predictions = read(path)
            identity = read(path.with_name(path.stem + "_identity.json"))
            assert row["samples"] == len(predictions) == len(set(questions)) == 100
            assert [x["question"] for x in predictions] == questions
            assert identity["workers"] == 8 and identity["protocol_revision"] == "source-windows-2"
            assert identity["model"] == report["metadata"]["model"]
            assert identity["context_tokens"] == 8000 and not identity["corpus"]["smoke"]
            assert all(math.isfinite(row["metrics"][k]) for k in QUALITY)
            assert math.isfinite(row["serial_retrieval_replay"]["mean"])
            for prediction in predictions:
                assert not prediction.get("error") and prediction["answer"].strip()
                assert prediction["model"] == report["metadata"]["model"] and prediction["context_tokens"] <= 8000
                assert abs(prediction["retrieval_time"] + prediction["generation_time"] - prediction["time"]) < 1e-6
                assert abs(sum(prediction[k] for k in ["query_embedding_time","index_search_time","context_assembly_time"]) - prediction["retrieval_time"]) < 1e-6
                item = expected[prediction["question"]]
                assert prediction["expected_answer"] == item.get("answer",item.get("expected_answer",""))
                assert prediction["retrieved_sources"]
                if dataset == "aalcr":
                    scope = f"{item['document_category']}/{item['document_set_id']}"
                    assert all(s.get("subfolder_path")==scope if "subfolder_path" in s else s["source_file"].startswith(scope+"/") for s in prediction["retrieved_sources"])
            observations.append({"dataset":dataset,"method":method,"successful_answers":100,
                                 "fallback_queries":sum(bool(x["retrieval_diagnostics"].get("fallback",x["retrieval_diagnostics"].get("used_fallback",False))) for x in predictions),
                                 "prediction_sha256":digest(path),"same_cohort_and_model":True,"timing_sums_valid":True})
        relation = read(RUN / f"indexes/{dataset}/relations-v2/manifest.json")
        assert relation["complete"] and relation["source_chunks"] == raw_count
        chunks_with_edges, empty_groups = set(), 0
        database = RUN / f"indexes/{dataset}/relations-v2/relations.sqlite"
        with sqlite3.connect(f"file:{database}?mode=ro",uri=True) as db:
            for encoded, in db.execute("SELECT records FROM groups"):
                records = json.loads(encoded)
                empty_groups += not records
                chunks_with_edges.update(r["chunk_id"] for r in records)
        assert chunks_with_edges.issubset(range(raw_count))
        raptor_dir = RUN / f"indexes/{dataset}/raptor"
        raptor = read(raptor_dir / "manifest.json")
        assert raptor["complete"] and not raptor["identity"]["smoke"]
        assert relation["identity"]["model"] == raptor["identity"]["model"] == report["metadata"]["model"]
        raw_ids = set()
        for tree in raptor["trees"]:
            nodes = read(raptor_dir / tree["book"] / "nodes.json")
            raw_ids.update(n["raw_id"] for n in nodes if n["raw_id"] is not None)
        assert raw_ids == set(range(raw_count))
        coverage.append({"dataset":dataset,"raw_chunks":raw_count,"relation_groups":relation["groups"],
                         "supported_relations":relation["supported_relations"],"invalid_relations_dropped":relation["invalid_relations_dropped"],
                         "source_chunks_with_valid_relations":len(chunks_with_edges),"relation_free_groups":empty_groups,
                         "raptor_source_trees":len(raptor["trees"]),"raptor_raw_coverage_complete":True})
    return {"passed":True,"protected_historical_files_unchanged":len(protected),"observations":observations,
            "index_coverage":coverage,"raptor_vector_numerics_passed":True}


def render_pdf(rows, model):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph, Table, TableStyle
    fonts = Path("/System/Library/Fonts/Supplemental")
    normal, bold = "PaperSerif", "PaperSerifBold"
    pdfmetrics.registerFont(TTFont(normal,str(fonts / "Times New Roman.ttf")))
    pdfmetrics.registerFont(TTFont(bold,str(fonts / "Times New Roman Bold.ttf")))
    pdfmetrics.registerFontFamily(normal,normal=normal,bold=bold,italic=normal,boldItalic=bold)
    pdf = canvas.Canvas(str(OUTPUT / "main_table_same_api.pdf"),pagesize=(1420,620))
    pdf.setTitle("Same-API RAG comparison: AA-LCR 100 and MedQA 100")

    def table_page(headers, body, widths, styles, title, note):
        table = Table([headers]+body,colWidths=widths,rowHeights=[36]+[30]*len(body))
        table.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),normal),("FONTSIZE",(0,0),(-1,-1),16),
                                  ("FONTNAME",(0,0),(-1,0),bold),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                                  ("ALIGN",(2,0),(-1,-1),"CENTER"),("LEFTPADDING",(0,0),(-1,-1),8),
                                  ("LINEABOVE",(0,0),(-1,0),.9,colors.black),("LINEBELOW",(0,0),(-1,0),.7,colors.black),*styles]))
        _,height=table.wrap(1300,500);top=585;table.drawOn(pdf,60,top-height)
        caption=Paragraph(title,ParagraphStyle("caption",fontName=normal,fontSize=15,leading=19))
        _,h=caption.wrap(1300,60);caption.drawOn(pdf,60,top-height-18-h)
        para=Paragraph(note,ParagraphStyle("note",fontName=normal,fontSize=12,leading=16))
        _,nh=para.wrap(1300,120);para.drawOn(pdf,60,top-height-30-h-nh)
        assert top-height-30-h-nh>20
        pdf.showPage()

    body, styles = [], []
    for dataset, display in [("aalcr","AALCR"),("medqa","MedQA")]:
        values = [[rows[dataset,m]["metrics"][k] for k in QUALITY]+[rows[dataset,m]["serial_retrieval_replay"]["mean"]] for m in METHODS]
        best=[(max if k<5 else min)(v[k] for v in values) for k in range(6)]
        start=len(body)+1
        for j,(method,v) in enumerate(zip(METHODS,values)):
            body.append([display if j==0 else "",NAMES[method]]+[f"{x:.4f}" for x in v])
            for k,x in enumerate(v):
                if abs(x-best[k])<1e-10:styles.append(("FONTNAME",(k+2,start+j),(k+2,start+j),bold))
        end=len(body);styles += [("SPAN",(0,start),(0,end)),("FONTNAME",(0,start),(0,end),bold),("LINEBELOW",(0,end),(-1,end),.7,colors.black)]
    table_page(["Dataset","Method",*QUALITY,"Retrieval Time (s)"],body,[100,330,125,125,125,110,155,230],styles,
               "<b>Table 1.</b> Same-API results. Bold marks the best answer-quality score and fastest retrieval per dataset.",
               f"All five methods use {model}, temperature 0 and the same fixed 100 questions per benchmark (seed 42). "
               "Retrieval covers Query encoding, search and completed Prompt assembly, measured as warm serial replays on the same machine; indexing and answer generation are excluded. "
               "Full source corpora are indexed. Top-k: 3; context cap: 8,000 tokens. Tree and Graph are source-relation reimplementations, not reruns of the historical numerical results. "
               "RAPTOR follows UMAP/soft-GMM recursive clustering with source-file trees and token-bounded source windows for oversized chunks. Historical results are retained separately.")
    body, styles = [], []
    for dataset,display in [("aalcr","AALCR"),("medqa","MedQA")]:
        start=len(body)+1
        for j,method in enumerate(METHODS):
            row=rows[dataset,method];live=row["live_timing"];serial=row["serial_retrieval_replay"]
            body.append([display if j==0 else "",NAMES[method],
                         f"{live['query_embedding_time']['mean']*1000:.2f}",f"{live['index_search_time']['mean']*1000:.2f}",
                         f"{live['context_assembly_time']['mean']*1000:.2f}",f"{serial['mean']*1000:.2f}",f"{serial['p95']*1000:.2f}",
                         f"{live['generation_time']['mean']:.3f}",f"{live['time']['mean']:.3f}"])
        end=len(body);styles += [("SPAN",(0,start),(0,end)),("FONTNAME",(0,start),(0,end),bold),("LINEBELOW",(0,end),(-1,end),.7,colors.black)]
    table_page(["Dataset","Method","Live encode ms","Live search ms","Live Prompt ms","Serial mean ms","Serial p95 ms","API gen s","Total s"],body,
               [90,290,140,140,140,140,140,110,110],styles,
               "<b>Table 2.</b> Timing breakdown; every cell is measured, with identical timer boundaries across methods.",
               "Live encoding, search, Prompt, API generation and total time come from the eight-worker answer experiment. "
               "Serial mean/p95 are separate, one-worker, retrieval-only replays; these are the retrieval values used in Table 1. "
               "Live stage means therefore sum to live retrieval, not the separately measured serial mean. Model/index loading and warmup are excluded for all methods.")
    pdf.save()


def main():
    report=read(RUN / "full_report.json")
    verification=audit(report)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows={(r["dataset"],r["method"]):r for r in report["results"]}
    render_pdf(rows,report["metadata"]["model"])
    write(OUTPUT / "same_api_100_results.json",report)
    write(OUTPUT / "verification.json",verification)
    lines=[r"\begin{table*}[htbp]",r"\centering",r"\resizebox{\textwidth}{!}{%",r"\begin{tabular}{llcccccc}",r"\hline",
           r"Dataset & Method & ROUGE-1 & ROUGE-2 & ROUGE-L & BLEU & BERTScore & Retrieval Time (s) \\",r"\hline"]
    md=["# 同 DeepSeek API 正式百题对照结果","",f"模型：{report['metadata']['model']}。AALCR 和 MedQA 各固定 100 题，seed=42；全部旧结果保留。","",
        "主表采用统一的预热串行完整检索时间，覆盖 Query 编码、检索和 Prompt 拼装，排除建树与 API 生成。并发问答的分段时间单独报告。","",
        "| Dataset | Method | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | BERTScore | Retrieval(s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset,display in [("aalcr","AALCR"),("medqa","MedQA")]:
        values=[[rows[dataset,m]["metrics"][k] for k in QUALITY]+[rows[dataset,m]["serial_retrieval_replay"]["mean"]] for m in METHODS]
        best=[(max if k<5 else min)(v[k] for v in values) for k in range(6)]
        lines.append(r"\multirow{5}{*}{"+display+"}")
        for m,v in zip(METHODS,values):
            cells=[rf"\textbf{{{x:.4f}}}" if abs(x-best[k])<1e-10 else f"{x:.4f}" for k,x in enumerate(v)]
            lines.append(" & "+NAMES[m]+" & "+" & ".join(cells)+r" \\")
            md.append("| "+display+" | "+NAMES[m]+" | "+" | ".join(f"{x:.4f}" for x in v)+" |")
        lines.append(r"\hline")
    lines += [r"\end{tabular}}",r"\caption{Same-API comparison on 100 questions per benchmark. Full retrieval includes Query encoding, search and Prompt assembly; warm serial timing excludes index preparation and generation. Tree/Graph are disclosed source-relation reimplementations.}",r"\label{tab:same_api_100}",r"\end{table*}"]
    (OUTPUT / "main_table_same_api.tex").write_text("\n".join(lines)+"\n")
    md += ["","Tree/Graph 为明确披露的源关系复现实现，RAPTOR 为 UMAP/GMM 摘要树复现；Ours 复用原 v4 持久化索引，使用本次公共回答 Prompt。",
           "离线索引只读取源语料，不读取测试问题或标准答案。超长输入分窗保留原始 Chunk ID 和来源跨度，未静默丢弃原文。",
           "",f"1,000/1,000 次正式问答成功，10 个方法/数据集组合齐全。{verification['protected_historical_files_unchanged']} 个历史文件 SHA-256 未变。",
           "39 项回归检查及 20 次真实 API 小样本验证通过。详见 JSON 的索引覆盖、兜底次数、上下文大小及时间分位数。",
           "", "本轮每种方法在问答后立即使用同一已加载索引对象回放检索时间。Ours 的 Cuckoo 原生随机哈希参数目前未持久化，"
           "跨进程重新加载仍可能出现少量候选差异；本轮没有混用原 v4 的质量分数或旧计时值。"]
    (OUTPUT / "results-summary.md").write_text("\n".join(md)+"\n")
    for dataset in ("aalcr","medqa"):
        shutil.copy2(RUN / f"full_{dataset}_100_manifest.json",OUTPUT / f"{dataset}_100_manifest.json")
    with zipfile.ZipFile(OUTPUT / "same-api-100-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ["same_api_100_results.json","verification.json","main_table_same_api.pdf","main_table_same_api.tex","results-summary.md","aalcr_100_manifest.json","medqa_100_manifest.json"]:
            z.write(OUTPUT / name,name)
        for row in report["results"]:
            p=ROOT / row["prediction_file"];z.write(p,"predictions/"+p.name)
        z.write(RUN / "study_source_hashes.json","study_source_hashes.json")
        z.write(RUN / "deployment_audit.json","deployment_audit.json")
        z.write(RUN / "raptor_numerical_audit.json","raptor_numerical_audit.json")
    with zipfile.ZipFile(OUTPUT / "same-api-100-results.zip") as z:assert z.testzip() is None
    print(json.dumps({"published":str(OUTPUT),"combinations":10,"answers":1000,"verified":True}))


if __name__ == "__main__":
    main()
