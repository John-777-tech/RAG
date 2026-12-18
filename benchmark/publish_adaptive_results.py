"""Publish complete adaptive results with unchanged historical baseline values."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.update_paper_main_table import (
    BASELINES, assert_published_baselines, bridge_rows, standalone_table, update_manuscript,
)


def make_pdf(destination: Path, summary: dict, bridges: dict) -> None:
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph, Table, TableStyle

    headers = ["Dataset", "Method", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore", "Retrieval Time (s)"]
    body = [headers]
    styles = [
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 16),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
    ]
    for dataset, display in [("aalcr", "AALCR"), ("medqa", "MedQA")]:
        rows = BASELINES[dataset] + bridges[dataset]
        start = len(body)
        best = []
        for index in range(6):
            values = [row[1][index] for row in rows if row[1][index] is not None]
            best.append(min(values) if index == 5 else max(values))
        for offset, (method, values) in enumerate(rows):
            method = "Raptor (Sarthi et al., 2024)" if method.startswith("Raptor") else method
            body.append([display if offset == 0 else "", method] + ["-" if value is None else f"{value:.4f}" for value in values])
            for index, value in enumerate(values):
                if value is not None and abs(value - best[index]) < 5e-8 and (index != 5 or not summary["metadata"].get("retrieval_timing_replay")):
                    styles.append(("FONTNAME", (index + 2, start + offset), (index + 2, start + offset), "Times-Bold"))
        end = len(body) - 1
        styles.extend([
            ("SPAN", (0, start), (0, end)),
            ("FONTNAME", (0, start), (0, end), "Times-Bold"),
            ("LINEBELOW", (0, end), (-1, end), 0.7, colors.black),
        ])
    table = Table(body, colWidths=[100, 300, 120, 120, 120, 100, 130, 210], rowHeights=[32] + [28] * (len(body) - 1))
    table.setStyle(TableStyle(styles))
    page_height = 550 if summary["metadata"].get("retrieval_timing_replay") else 480
    page_top = page_height - 35
    pdf = canvas.Canvas(str(destination), pagesize=(1320, page_height))
    pdf.setTitle("Bridge-RAG: adaptive main results")
    _, height = table.wrap(1200, 400)
    table.drawOn(pdf, 60, page_top - height)
    caption = Paragraph(
        "<b>Table 1.</b> Main results on the benchmarks. Bold marks the best "
        + ("answer-quality score" if summary["metadata"].get("retrieval_timing_replay") else "value") + " per dataset.",
        ParagraphStyle("caption", fontName="Times-Roman", fontSize=15, leading=18),
    )
    _, caption_height = caption.wrap(1200, 50)
    caption.drawOn(pdf, 60, page_top - height - 18 - caption_height)
    model = summary["metadata"]["model"]
    timing_note = (
        "Ours retrieval times include query vector encoding, retrieval and completed prompt assembly; "
        "index/model loading, warmup and answer generation are excluded. "
        "Timings are serial retrieval-only replays of the original cohorts, with no API calls. "
        "Historical baseline timing boundaries were not remeasured and may differ."
        if summary["metadata"].get("retrieval_timing_replay") else
        "New Ours retrieval times cover the retrieval function after initial query embedding; "
        "index preparation, prompt assembly and answer generation are excluded."
    )
    note = Paragraph(
        f"Historical baseline numbers are unchanged. Adaptive Ours was evaluated with {model}; "
        "retrieval latency was measured on an Apple M4 CPU with 16 GiB memory. These are updated Ours results, "
        "not a controlled same-generator or same-hardware comparison with the historical baselines. "
        "AA-LCR: 100 questions; MedQA: 1,000 questions using 18 English medical textbooks; sample seed: 42. "
        "Ours uses concise final-answer formatting. " + timing_note,
        ParagraphStyle("note", fontName="Times-Roman", fontSize=12, leading=15),
    )
    _, note_height = note.wrap(1200, 80)
    note.drawOn(pdf, 60, page_top - height - 28 - caption_height - note_height)
    pdf.save()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=ROOT / "benchmark/results/bridge_v4/optimized_bridge_metrics.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT.parents[2] / "outputs/bridge-rag-v4")
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if not summary.get("metadata", {}).get("passed"):
        raise RuntimeError("Full experiment has not passed; refusing to publish a main table")
    rows = {row["dataset"]: row for row in summary["results"]}
    if set(rows) != {"aalcr", "medqa"} or rows["aalcr"]["samples"] != 100 or rows["medqa"]["samples"] != 1000:
        raise RuntimeError("Both complete benchmark samples are required")
    for row in rows.values():
        for key in ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore", "平均检索时间(秒)"]:
            if not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]):
                raise RuntimeError(f"Invalid metric: {key}")
    run_root = Path(summary["metadata"].get("run_root", ROOT / "work/optimized_run"))
    if str(summary["metadata"].get("index_version", "")).startswith("bridge-rag-v4"):
        if not json.loads((run_root / "final_audit.json").read_text()).get("passed"):
            raise RuntimeError("V4 final audit must pass before publication")
    expected = json.loads((run_root / "baseline_hashes.json").read_text())
    old_root = ROOT.parents[1] / "CFT-RAG-2025/benchmark/results"
    for relative, digest in expected.items():
        if hashlib.sha256((old_root / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Historical result file changed: {relative}")
    bridges = bridge_rows(summary)
    source_path = ROOT.parents[1] / "paper_source_2603.26668/latex/acl_latex.tex"
    source = source_path.read_text(encoding="utf-8")
    assert_published_baselines(source)
    updated = update_manuscript(source, bridges)
    assert_published_baselines(updated)
    model_tex = summary["metadata"]["model"].replace("_", r"\_")
    old_caption = r"\caption{Main results on the benchmarks. Bold marks the best performance per dataset.}"
    new_caption = (
        r"\caption{Main results on the benchmarks. Bold marks the best performance per dataset. "
        r"Historical baseline values are unchanged. Adaptive Ours uses \texttt{" + model_tex +
        r"} and concise final-answer formatting; its retrieval latency is measured locally, not under the historical baseline hardware conditions.}"
    )
    updated = updated.replace(old_caption, new_caption, 1)
    standalone = standalone_table(bridges).replace(old_caption, new_caption, 1)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "main_table_adaptive.tex").write_text(standalone, encoding="utf-8")
    (output / "acl_latex_adaptive.tex").write_text(updated, encoding="utf-8")
    (output / "Bridge-RAG-adaptive-metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    make_pdf(output / "main_table_adaptive.pdf", summary, bridges)
    with zipfile.ZipFile(output / "Bridge-RAG-adaptive-results.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in [args.summary, run_root / "smoke_report.json", run_root / "full_report.json", run_root / "baseline_hashes.json"]:
            archive.write(path, path.name)
        for path in [run_root / "final_audit.json", run_root / "decline_diagnostics.json", run_root / "prior_ours_comparison.json", run_root / "source_hashes.json", run_root / "transport_smoke.json", run_root / "prior_release_preservation.json", run_root / "financial_hierarchy_regression.json"]:
            if path.is_file():
                archive.write(path, path.name)
        for record in summary["metadata"].get("datasets", []):
            context_report = ROOT / record.get("context_index", "missing")
            context_report = context_report.with_suffix(".report.json")
            if context_report.is_file():
                archive.write(context_report, f"indexes/{record['dataset']}_entity_context_report.json")
        equivalence_report = run_root / "entity_mapping_equivalence.json"
        if equivalence_report.is_file():
            archive.write(equivalence_report, equivalence_report.name)
        cosine_report = run_root / "cosine_batch_equivalence.json"
        if cosine_report.is_file():
            archive.write(cosine_report, cosine_report.name)
        for name, count in [("aalcr", 100), ("medqa", 1000)]:
            path = ROOT / rows[name].get("prediction_file", f"benchmark/results/optimized_bridge_adaptive/{name}_full_adaptive_{count}.json")
            archive.write(path, f"predictions/{path.name}")
            manifest = run_root / f"full_{name}_sample_manifest.json"
            archive.write(manifest, f"manifests/{manifest.name}")
    patch_files = [
        ".env.example", "benchmark/RUN_OPTIMIZED_BRIDGE_PAPER.md",
        "benchmark/check_model_endpoint.py", "benchmark/check_financial_hierarchy.py",
        "benchmark/run_adaptive_bridge.py", "benchmark/run_optimized_bridge_paper.py",
        "benchmark/run_benchmark.py", "benchmark/prepare_paper_datasets.py",
        "benchmark/extract_entities_and_chunks.py", "benchmark/extract_entity_shards.py",
        "benchmark/update_paper_main_table.py", "benchmark/publish_adaptive_results.py",
        "entity/ruler.py", "rag_base/bridge_enhancements.py", "rag_base/bridge_retrieval.py",
        "rag_base/build_index.py", "rag_base/rag_complete.py", "rag_base/embed_model.py",
        "rag_base/entity_context.py", "rag_base/semantic_index.py", "rag_base/api_budget.py", "benchmark/diagnose_bridge_decline.py", "benchmark/compare_bridge_releases.py",
        "benchmark/audit_v4_experiment.py",
        "trag_tree/abstract_tree.py", "trag_tree/abstract_node.py", "trag_tree/build.py",
        "trag_tree/hash.py", "trag_tree/set_cuckoo_abstract_addresses.py",
        "TRAG-cuckoofilter/CMakeLists.txt", "TRAG-cuckoofilter/cuckoo_bind.cpp",
        "TRAG-cuckoofilter/src/node.h", "TRAG-cuckoofilter/src/cuckoofilter.h",
        "TRAG-cuckoofilter/src/singletable.h",
    ]
    patch_files += [str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("test_*.py")]
    with zipfile.ZipFile(output / "Bridge-RAG-adaptive-code-patch.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in patch_files:
            archive.write(ROOT / relative, relative)
    print(f"Published adaptive main table; verified {len(expected)} historical result files")


if __name__ == "__main__":
    main()
