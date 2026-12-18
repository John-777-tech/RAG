"""Combine the updated main table with measured baseline latency comparisons."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
OUTPUT = PROJECT / "outputs/bridge-rag-updated-comparison"
METHODS = ["naive", "raptor", "tree", "graph", "bridge"]
NAMES = {"naive": "Naive RAG", "raptor": "RAPTOR", "tree": "Tree RAG", "graph": "Graph RAG", "bridge": "Bridge RAG (Adaptive, Ours)*"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph, Table, TableStyle
    from pypdf import PdfReader, PdfWriter
    import pdfplumber

    OUTPUT.mkdir(parents=True, exist_ok=True)
    originals = PROJECT / "outputs/same-api-100"
    fixed = PROJECT / "outputs/bridge-cache-fix"
    diagnosis = PROJECT / "outputs/bridge-post-cache-diagnosis"
    protected = {str(path): sha(path) for folder in [originals, fixed, diagnosis] for path in folder.iterdir() if path.is_file()}
    source = read(originals / "same_api_100_results.json")
    fix_report = read(fixed / "verification.json")
    diagnostic_report = read(diagnosis / "report.json")
    assert source["metadata"]["passed"] and fix_report["passed"] and diagnostic_report["passed"]
    rows = {(row["dataset"], row["method"]): row for row in source["results"]}
    fixes = {row["dataset"]: row for row in fix_report["datasets"]}
    probes = {row["dataset"]: row for row in diagnostic_report["datasets"]}
    fonts = Path("/System/Library/Fonts/Supplemental")
    for name, file in [("PaperSerif", "Times New Roman.ttf"), ("PaperSerifBold", "Times New Roman Bold.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily("PaperSerif", normal="PaperSerif", bold="PaperSerifBold", italic="PaperSerif", boldItalic="PaperSerifBold")
    body, styles, expected, evidence = [], [], [], []
    for dataset, display in [("aalcr", "AALCR"), ("medqa", "MedQA")]:
        ours = fixes[dataset]["after"]["total"]
        start = len(body) + 1
        timings = [fixes[dataset]["after"]["total"] if method == "bridge" else rows[dataset, method]["serial_retrieval_replay"]["mean"] for method in METHODS]
        for i, method in enumerate(METHODS):
            row = rows[dataset, method]
            assert row["samples"] == 100
            mean = timings[i]
            p95 = fixes[dataset]["after"]["p95"] if method == "bridge" else row["serial_retrieval_replay"]["p95"]
            ratio, extra = ours / mean, (ours - mean) * 1000
            texts = [f"{mean * 1000:.2f}", f"{p95 * 1000:.2f}"]
            comparison = [f"{ratio:.2f}", f"{extra:.2f}"] if method != "bridge" else ["-", "-"]
            expected += texts + ([] if method == "bridge" else comparison)
            body.append([display if i == 0 else "", NAMES[method], "100", *texts, *comparison])
            if mean == min(timings):
                styles.append(("FONTNAME", (3, start + i), (3, start + i), "PaperSerifBold"))
            evidence.append({"dataset": dataset, "method": method, "samples": 100, "mean_seconds": mean,
                             "p95_seconds": p95, "ours_over_method": ratio, "ours_extra_ms": extra,
                             "timing_source": "cache-fix validated replay" if method == "bridge" else "original same-API serial replay"})
        end = len(body)
        styles += [("SPAN", (0, start), (0, end)), ("FONTNAME", (0, start), (0, end), "PaperSerifBold"),
                   ("LINEBELOW", (0, end), (-1, end), .7, colors.black)]

    timing_path = OUTPUT / "timing_comparison.pdf"
    pdf = canvas.Canvas(str(timing_path), pagesize=(1420, 620))
    table = Table([["Dataset", "Method", "N", "Mean (ms)", "p95 (ms)", "Ours / Method", "Extra Ours (ms)"]] + body,
                  colWidths=[100, 330, 80, 170, 170, 200, 250], rowHeights=[36] + [30] * 10)
    table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "PaperSerif"), ("FONTSIZE", (0, 0), (-1, -1), 16),
                               ("FONTNAME", (0, 0), (-1, 0), "PaperSerifBold"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("ALIGN", (2, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 8),
                               ("LINEABOVE", (0, 0), (-1, 0), .9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), .7, colors.black), *styles]))
    _, height = table.wrap(1300, 500)
    table.drawOn(pdf, 60, 585 - height)
    caption = Paragraph("<b>Table 2.</b> Full retrieval latency compared with every baseline. Bold marks the fastest mean per dataset.",
                        ParagraphStyle("caption", fontName="PaperSerif", fontSize=15, leading=19))
    _, ch = caption.wrap(1300, 50)
    caption.drawOn(pdf, 60, 585 - height - 18 - ch)
    note = Paragraph("All times cover Query encoding, complete retrieval and Prompt assembly, excluding model/index loading, warmup, tree/index construction and answer generation. "
                     "Baseline values are unchanged; * Ours uses the validated cache-fix replay. Mean and p95 match the main-table timing source. "
                     "Ratio = Ours mean / method mean; values above 1 mean Ours is slower. Extra time = Ours mean minus method mean. "
                     "Methods share the same protocol and machine but were replayed in separate runs; these are descriptive comparisons, not paired significance tests.",
                     ParagraphStyle("note", fontName="PaperSerif", fontSize=12, leading=16))
    _, nh = note.wrap(1300, 100)
    note_bottom = 585 - height - 30 - ch - nh
    note.drawOn(pdf, 60, note_bottom)
    assert note_bottom > 145

    pdf.setFont("PaperSerifBold", 12)
    pdf.drawString(60, 130, "Separate diagnostic only: Query-vector reuse is NOT deployed and is NOT used in Tables 1-2.")
    probe_body = [["Dataset", "Status", "Control (ms)", "Reuse trial (ms)", "Identical full Prompts"]]
    for dataset, display in [("aalcr", "AALCR"), ("medqa", "MedQA")]:
        p = probes[dataset]
        assert p["reuse_identical_prompts"] == p["reuse_identical_diagnostics"] == 100
        probe_body.append([display, "In-memory diagnostic", f"{p['normal']['total'] * 1000:.2f}",
                           f"{p['reuse']['total'] * 1000:.2f}", "100 / 100"])
    probe = Table(probe_body, colWidths=[100, 330, 220, 220, 430], rowHeights=[20] * 3)
    probe.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "PaperSerif"), ("FONTSIZE", (0, 0), (-1, -1), 12),
                               ("FONTNAME", (0, 0), (-1, 0), "PaperSerifBold"), ("ALIGN", (2, 0), (-1, -1), "CENTER"),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 8),
                               ("LINEABOVE", (0, 0), (-1, 0), .5, colors.black), ("LINEBELOW", (0, 0), (-1, 0), .4, colors.black),
                               ("LINEBELOW", (0, 2), (-1, 2), .5, colors.black)]))
    probe.wrap(1300, 60)
    probe.drawOn(pdf, 60, 59)
    pdf.setFont("PaperSerif", 11)
    pdf.drawString(60, 40, "The probe used a separate run; MedQA's small difference may reflect timing variation. No new answer API calls were made.")
    pdf.showPage()
    pdf.save()

    result = OUTPUT / "bridge_rag_results_and_timing_updated.pdf"
    writer = PdfWriter()
    writer.append(PdfReader(fixed / "main_table_same_api_cache_fix.pdf"))
    writer.append(PdfReader(timing_path))
    writer.add_metadata({"/Title": "Bridge RAG: updated results and full retrieval comparison", "/Subject": "AA-LCR 100, MedQA 100; baseline values preserved; Ours cache-fix timing"})
    with result.open("wb") as stream:
        writer.write(stream)
    (OUTPUT / "timing_comparison_data.json").write_text(json.dumps({"rows": evidence, "probe_not_in_main_table": True,
                                                                 "sources": [str(originals / "same_api_100_results.json"), str(fixed / "verification.json"), str(diagnosis / "report.json")]}, indent=2))
    with pdfplumber.open(result) as doc:
        assert len(doc.pages) == 2
        main_numbers = re.findall(r"\b\d+\.\d{4}\b", doc.pages[0].crop((60, 35, 1360, 371)).extract_text())
        previous = read(fixed / "table_data.json")
        main_expected = []
        for row in previous["rows"]:
            main_expected.extend(f"{row['metrics'][metric]:.4f}" for metric in ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore"])
            main_expected.append(f"{row['retrieval_seconds']:.4f}")
        assert Counter(main_numbers) == Counter(main_expected)
        table_numbers = re.findall(r"\b\d+\.\d{2}\b", doc.pages[1].crop((60, 35, 1360, 371)).extract_text())
        assert Counter(table_numbers) == Counter(expected)
        for page in doc.pages:
            assert all(0 <= c["x0"] < c["x1"] <= page.width and 0 <= c["top"] < c["bottom"] <= page.height for c in page.chars)
    assert all(sha(Path(path)) == value for path, value in protected.items())
    (OUTPUT / "verification.json").write_text(json.dumps({"passed": True, "pages": 2, "main_numeric_cells": 60,
                                                        "comparison_numeric_cells": len(expected), "protected_files_unchanged": len(protected),
                                                        "pdf_sha256": sha(result), "source_sha256": protected}, indent=2))
    print(result)


if __name__ == "__main__":
    main()
