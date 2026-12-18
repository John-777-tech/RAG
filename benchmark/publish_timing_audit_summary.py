"""Publish a standalone summary of saved quality scores and retrieval replay."""
import csv
import hashlib
import json
from pathlib import Path
import re

import pdfplumber
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1].parents[2]
OUTPUT = ROOT / "outputs/bridge-results-summary"
QUALITY = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore")
METHODS = {
    "naive": "Naive RAG",
    "raptor": "RAPTOR",
    "tree": "Tree RAG (HNSW, bounded)",
    "graph": "Graph RAG (HNSW, bounded)",
    "recovery": "Bridge RAG (Exact recovery)",
}
DATASETS = {"aalcr": "AALCR", "medqa": "MedQA"}


def load(path):
    return json.loads(path.read_text())


def main():
    paths = {
        "baseline": ROOT / "outputs/same-api-100/same_api_100_results.json",
        "recovery": ROOT / "outputs/bridge-exact-recovery/full_report.json",
        "timing": ROOT / "outputs/bridge-timing-audit/replay_100.json",
        "repeated": ROOT / "outputs/bridge-timing-audit/replay_100_repeat_orders.json",
    }
    before = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    baseline, recovery, timing, repeated = (load(path) for path in paths.values())
    assert baseline["metadata"]["passed"] and recovery["passed"] and timing["passed"] and repeated["passed"]
    assert timing["api_calls"] == repeated["api_calls"] == 0
    baseline_rows = {(row["dataset"], row["method"]): row for row in baseline["results"]}
    variants = {(row["dataset"], row["variant"]): row for row in recovery["datasets"]}
    timings = {row["dataset"]: row for row in timing["datasets"]}
    repeat = repeated["datasets"][0]
    assert repeat["dataset"] == "medqa" and repeat["samples"] == 100
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, display in DATASETS.items():
        assert timings[dataset]["samples"] == 100
        for method, label in METHODS.items():
            own = method == "recovery"
            quality = variants[dataset, "exact"] if own else baseline_rows[dataset, method]
            replay = timings[dataset]["methods"][method]
            assert quality["samples"] == 100
            row = {
                "Dataset": display, "Method": label, "N": 100,
                "Quality source": "exact recovery answer run" if own else "retained same-API answers",
                **{metric: quality["metrics"][metric] for metric in QUALITY},
                "Replay mean ms": replay["total"]["mean"] * 1000,
                "Replay p95 ms": replay["total"]["p95"] * 1000,
                "Replay prompt matches out of 100": replay["prompt_matches_answer_run"],
                "MedQA warmed contiguous mean ms": (
                    repeat["warm_order_check"]["contiguous"][method]["total"]["mean"] * 1000
                    if dataset == "medqa" else ""
                ),
                "MedQA warmed contiguous prompt matches out of 100": (
                    repeat["warm_order_check"]["contiguous"][method]["prompt_matches_answer_run"]
                    if dataset == "medqa" else ""
                ),
            }
            rows.append(row)
    with (OUTPUT / "results_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fonts = Path("/System/Library/Fonts/Supplemental")
    for name, file in [("SummarySerif", "Times New Roman.ttf"), ("SummaryBold", "Times New Roman Bold.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily("SummarySerif", normal="SummarySerif", bold="SummaryBold")
    pdf_path = OUTPUT / "bridge_rag_results_summary.pdf"
    width, height, margin = 1220, 685, 48
    pdf = canvas.Canvas(str(pdf_path), pagesize=(width, height))
    pdf.setTitle("Bridge RAG results: AALCR and MedQA, 100 questions each")
    rule = colors.HexColor("#bfccda")
    navy = colors.HexColor("#142941")
    light = colors.HexColor("#eaf1f7")
    size = width - 2 * margin
    bounds = []

    def title(heading, detail, number):
        pdf.setFillColor(navy)
        pdf.setFont("SummaryBold", 26)
        pdf.drawString(margin, height - 52, heading)
        pdf.setFont("SummarySerif", 14)
        pdf.drawString(margin, height - 76, detail)
        pdf.setStrokeColor(rule)
        pdf.line(margin, 39, width - margin, 39)
        pdf.setFont("SummarySerif", 11)
        pdf.drawString(margin, 22, "Bridge RAG  /  Fixed AA100 and MedQA100")
        pdf.drawRightString(width - margin, 22, str(number))
        return height - 100

    def label(value, top):
        pdf.setFillColor(navy)
        pdf.setFont("SummaryBold", 16)
        pdf.drawString(margin, top, value)
        return top - 11

    def paragraph(value, top):
        p = Paragraph(value, ParagraphStyle("note", fontName="SummarySerif", fontSize=13, leading=17, textColor=navy))
        _, h = p.wrap(size, height)
        p.drawOn(pdf, margin, top - h)
        assert top - h > 44
        return top - h - 12

    def table(headers, body, columns, top, groups=()):
        t = Table([headers, *body], colWidths=columns, rowHeights=[31] + [28] * len(body))
        style = [
            ("FONTNAME", (0, 0), (-1, -1), "SummarySerif"),
            ("FONTSIZE", (0, 0), (-1, -1), 14),
            ("FONTNAME", (0, 0), (-1, 0), "SummaryBold"),
            ("TEXTCOLOR", (0, 0), (-1, -1), navy),
            ("BACKGROUND", (0, 0), (-1, 0), light),
            ("LINEBELOW", (0, 0), (-1, 0), .8, rule),
            ("LINEBELOW", (0, -1), (-1, -1), .8, rule),
            ("ALIGN", (2, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ]
        for start, end in groups:
            style.append(("LINEBELOW", (0, end), (-1, end), .7, rule))
            style.append(("FONTNAME", (0, start), (0, start), "SummaryBold"))
        for i, row in enumerate(body, start=1):
            if "recovery" in row[1].lower():
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f0f7f4")))
        t.setStyle(TableStyle(style))
        w, h = t.wrap(size, height)
        assert w <= size and top - h > 44
        t.drawOn(pdf, margin, top - h)
        decimals = [str(cell) for row in body for cell in row if re.fullmatch(r"\d+\.\d+", str(cell))]
        bounds.append((pdf.getPageNumber(), (margin, height - top, margin + w, height - top + h), decimals))
        return top - h - 15

    y = title("Bridge RAG benchmark results", "Answer quality and full retrieval timing collected under separate protocols", 1)
    y = label("AALCR and MedQA | 100 questions per dataset", y)
    body = []
    for i, row in enumerate(rows):
        body.append([
            row["Dataset"] if i % len(METHODS) == 0 else "",
            row["Method"], *[f"{row[key]:.4f}" for key in QUALITY],
            f'{row["Replay mean ms"]:.2f}', f'{row["Replay p95 ms"]:.2f}',
        ])
    y = table(["Dataset", "Method", *QUALITY, "Mean (ms)", "p95 (ms)"],
              body, [86, 256, 110, 110, 110, 85, 110, 122, 135], y, [(1, 5), (6, 10)])
    y = paragraph(
        "<b>Quality.</b> The four baseline scores come from the original same-API answer experiment. "
        "Bridge RAG uses the subsequent exact-recovery answers. All scores use the fixed 100 questions per dataset and deepseek-v4.1-flash.",
        y,
    )
    paragraph(
        "<b>Timing.</b> One-thread, order-rotated retrieval replay includes query encoding, search and complete Prompt assembly. "
        "Loading, indexing and API generation are excluded. All baseline Prompts matched their answer runs. "
        "Bridge matched 100/100 on AALCR and 97/100 on MedQA after index reload. "
        "The MedQA Bridge timing here describes the replay, and its quality score describes the earlier answer run.",
        y,
    )
    pdf.showPage()
    y = title("MedQA timing sensitivity and quality recovery", "Each timing row covers the same 100 MedQA questions", 2)
    y = label("MedQA retrieval time by replay order", y)
    body = []
    for method, label_text in METHODS.items():
        views = [repeat["methods"][method], *(repeat["warm_order_check"][order][method] for order in ("contiguous", "alternated"))]
        body.append(["MedQA" if not body else "", label_text, *[f"{view['total']['mean'] * 1000:.2f}" for view in views],
                     f"{views[1]['total']['p95'] * 1000:.2f}"])
    y = table(["Dataset", "Method", "Initial rotated (ms)", "Warmed contiguous (ms)", "Warmed rotated (ms)", "Contiguous p95 (ms)"],
              body, [86, 256, 185, 203, 193, 201], y)
    y = paragraph(
        "The three passes above share one loaded process and index set. All five methods' Prompts matched their answer-run Prompts on every MedQA question in the warmed contiguous pass. "
        "The initial pass is separate from the two-dataset replay on page 1. Tree and Graph use HNSW and bounded expansion. "
        "These rows do not measure the supplement's per-entity BFS path.",
        y,
    )
    y = label("Bridge RAG ROUGE-1 across answer runs", y)
    body = []
    for dataset, display in DATASETS.items():
        body.append([display, "Bridge RAG", f"{baseline_rows[dataset, 'bridge']['metrics']['ROUGE-1']:.4f}",
                     f"{variants[dataset, 'token_no_route']['metrics']['ROUGE-1']:.4f}",
                     f"{variants[dataset, 'exact']['metrics']['ROUGE-1']:.4f}"])
    y = table(["Dataset", "Method", "Historical Ours", "Same-round token control", "Exact recovery"],
              body, [86, 256, 235, 320, 227], y)
    paragraph("The token control and exact recovery were run together. The question-paired 95% intervals for the ROUGE-1 gain include zero on both datasets.", y)
    pdf.save()

    with pdfplumber.open(pdf_path) as document:
        assert len(document.pages) == 2
        for number, box, expected in bounds:
            page = document.pages[number - 1]
            values = re.findall(r"(?<![\d.])\d+\.\d+(?![\d.])", page.crop(box).extract_text())
            assert values == expected, (number, values, expected)
        for page in document.pages:
            assert all(0 <= char["x0"] <= char["x1"] <= width and 0 <= char["top"] <= char["bottom"] <= height
                       for char in page.chars)
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == before[key] for key, path in paths.items())
    print(f"Verified {len(rows)} rows and {len(bounds)} PDF tables.")


if __name__ == "__main__":
    main()
