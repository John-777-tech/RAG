"""Build the paper-style main table from the latest matching DeepSeek runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import pdfplumber
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT.parents[2] / "outputs"
OUT = OUTPUTS / "bridge-main-table-adaptive"
METRICS = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore")
HEADER = ("Dataset", "Method", *METRICS, "Retrieval Time (s)")
METHODS = {
    "naive": "Naive RAG", "raptor": "RAPTOR (Sarthi et al., 2024)",
    "tree_bfs": "Tree RAG (BFS)", "graph_entity": "Graph RAG (per-entity)",
    "recovery": "Bridge RAG (Adaptive, Ours)",
}
DATASETS = {"aalcr": "AALCR", "medqa": "MedQA"}
CAPTION = (
    "Main results on the fixed 100 questions per benchmark using deepseek-v4.1-flash. "
    "Bold marks the best value per dataset. Tree uses per-entity BFS, and Graph uses one TF-IDF cosine lookup per recognized entity. "
    "Bridge RAG chooses traversal depth per query."
)
NOTE = (
    "Retrieval time is the warm serial mean per query in seconds. It includes query encoding, evidence retrieval and full Prompt assembly. "
    "Offline indexing and answer generation are excluded. Results come from separate runs with the same timing boundary. "
    "Naive and RAPTOR use the retained same-API runs. Tree and Graph follow the ZIP retrieval paths using the shared source relations. "
    "Ours uses the exact-recovery answer run and its matched retrieval timing."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raptor-2000", type=Path, help="Replace RAPTOR rows in the PDF from a completed report")
    args = parser.parse_args()
    files = [
        OUTPUTS / "same-api-100/same_api_100_results.json",
        OUTPUTS / "bridge-zip-entity-comparison/comparison_results.json",
        ROOT / "work/v4_run/full_report.json",
    ]
    snapshots = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    study, zip_study, config = (json.loads(path.read_text()) for path in files)
    assert study["metadata"]["passed"] and zip_study["zip_study"]["passed"]
    assert zip_study["new_formal_answers"] == 400
    assert study["metadata"]["model"] == zip_study["model"] == "deepseek-v4.1-flash"
    assert config["bridge_config"]["adaptive_traversal"]
    baseline = {(row["dataset"], row["method"]): row for row in study["results"]}
    latest = {(row["dataset"], row["method"]): row for row in zip_study["rows"]}
    updated = {}
    if args.raptor_2000:
        result = json.loads(args.raptor_2000.read_text())
        assert result["passed"] and result["stage"] == "full" and result["successful_answers"] == 200
        assert result["identity"]["model"] == study["metadata"]["model"] and result["identity"]["budget"] == 2000
        updated = {row["dataset"]: row for row in result["results"]}
        assert set(updated) == set(DATASETS)
        assert all(row["max_context_tokens"] <= 2000 and row["method"] == "raptor" for row in updated.values())

    groups = []
    for dataset, label in DATASETS.items():
        rows = []
        for method, name in METHODS.items():
            if method == "raptor" and dataset in updated:
                source = updated[dataset]
                mean_seconds = source["serial_retrieval_replay"]["mean"]
            elif method in ("naive", "raptor"):
                source = baseline[dataset, method]
                mean_seconds = source["serial_retrieval_replay"]["mean"]
            else:
                source = latest[dataset, method]
                mean_seconds = source["mean_ms"] / 1000
            assert source["samples"] == 100
            values = [source["metrics"][key] for key in METRICS] + [mean_seconds]
            rows.append((method, name, values))
        best = [(min if i == len(METRICS) else max)(row[2][i] for row in rows) for i in range(len(HEADER) - 2)]
        groups.append((label, rows, best))

    OUT.mkdir(parents=True, exist_ok=True)
    if updated:
        note = NOTE.replace(
            "Naive and RAPTOR use the retained same-API runs.",
            "RAPTOR reuses the existing trees and retrieves a ranked prefix across all levels with a 2,000-token context budget. "
            "Naive uses the retained same-API run.",
        )
        replace_raptor_pdf(groups, note, args.raptor_2000)
    else:
        pdf(groups, OUT / "main_table_adaptive.pdf")
        tex(groups)
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in snapshots.items())
    print("Verified 10 method rows and 60 numeric cells. Historical inputs unchanged.")


def main_table_numbers(path):
    with pdfplumber.open(path) as document:
        text = document.pages[0].extract_text()
    rows = [tuple(re.findall(r"\b\d+\.\d{4}\b", line)) for line in text.splitlines()]
    return [row for row in rows if len(row) == len(HEADER) - 2]


def replace_raptor_pdf(groups, note, report_path):
    path = OUT / "main_table_adaptive.pdf"
    tex_path = OUT / "main_table_adaptive.tex"
    backup = report_path.parent / "main_table_before_raptor_2000.pdf"
    tex_before = tex_path.read_bytes()
    old = main_table_numbers(path)
    assert len(old) == 10
    with TemporaryDirectory(prefix="verify-raptor-", dir=OUT) as temporary:
        candidate = Path(temporary) / path.name
        pdf(groups, candidate, note=note)
        new = main_table_numbers(candidate)
        assert len(new) == 10
        assert all(a == b for i, (a, b) in enumerate(zip(old, new)) if i not in (1, 6))
        if not backup.exists():
            assert new[1] != old[1] and new[6] != old[6]
            shutil.copy2(path, backup)
        candidate.replace(path)
    assert tex_path.read_bytes() == tex_before
    print("Replaced only the two RAPTOR metric rows in the main PDF.")


def pdf(groups, path, *, note=NOTE):
    font_dir = Path("/System/Library/Fonts/Supplemental")
    pdfmetrics.registerFont(TTFont("Paper", str(font_dir / "Times New Roman.ttf")))
    pdfmetrics.registerFont(TTFont("PaperBold", str(font_dir / "Times New Roman Bold.ttf")))
    pdfmetrics.registerFontFamily("Paper", normal="Paper", bold="PaperBold")
    widths = (96, 265, 110, 110, 110, 90, 121, 180)
    table_width, margin, page_height = sum(widths), 45, 500
    sheet = canvas.Canvas(str(path), pagesize=(table_width + 2 * margin, page_height))
    sheet.setTitle("Bridge RAG: main results with adaptive depth")
    body = []
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Paper"), ("FONTNAME", (0, 0), (-1, 0), "PaperBold"),
        ("FONTSIZE", (0, 0), (-1, -1), 17), ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), .85, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), .7, colors.black),
    ]
    expected = []
    for label, rows, best in groups:
        start = len(body) + 1
        for offset, (_, name, values) in enumerate(rows):
            index = start + offset
            cells = [f"{value:.4f}" for value in values]
            expected += cells
            body.append([label if not offset else "", name, *cells])
            for i, (value, winner) in enumerate(zip(values, best), 2):
                if value == winner:
                    style.append(("FONTNAME", (i, index), (i, index), "PaperBold"))
        end = len(body)
        style.extend([
            ("SPAN", (0, start), (0, end)), ("FONTNAME", (0, start), (0, start), "PaperBold"),
            ("LINEBELOW", (0, end), (-1, end), .7, colors.black),
        ])
    grid = Table([HEADER, *body], colWidths=widths, rowHeights=[30] + [27] * len(body))
    grid.setStyle(TableStyle(style))
    _, height = grid.wrap(table_width, page_height)
    top = page_height - 35
    grid.drawOn(sheet, margin, top - height)
    top -= height + 17
    for content, font_size, leading in [(f"<b>Table 1.</b> {CAPTION}", 13, 17), (note, 11.5, 15)]:
        paragraph = Paragraph(content, ParagraphStyle("paper", fontName="Paper", fontSize=font_size, leading=leading))
        _, paragraph_height = paragraph.wrap(table_width, page_height)
        top -= paragraph_height
        assert top > 22
        paragraph.drawOn(sheet, margin, top)
        top -= 10
    sheet.save()
    with pdfplumber.open(path) as document:
        assert len(document.pages) == 1
        page = document.pages[0]
        text = page.crop((margin, 35, margin + table_width, 35 + height)).extract_text()
        assert re.findall(r"\b\d+\.\d{4}\b", text) == expected
        assert text.count("Bridge RAG (Adaptive, Ours)") == 2
        assert all(0 <= c["x0"] <= c["x1"] <= page.width and 0 <= c["top"] <= c["bottom"] <= page.height for c in page.chars)


def tex(groups):
    lines = [
        r"% Requires graphicx, multirow, and the manuscript's natbib entry raptor.",
        r"\begin{table*}[htbp]", r"\centering", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}", r"\hline", " & ".join(HEADER) + r" \\", r"\hline",
    ]
    for label, rows, best in groups:
        for i, (method, name, values) in enumerate(rows):
            first = rf"\multirow{{{len(rows)}}}{{*}}{{\textbf{{{label}}}}}" if i == 0 else ""
            name = r"RAPTOR~\citep{raptor}" if method == "raptor" else name
            cells = [rf"\textbf{{{val:.4f}}}" if val == winner else f"{val:.4f}" for val, winner in zip(values, best)]
            lines.append(" & ".join([first, name, *cells]) + r" \\")
        lines.append(r"\hline")
    lines.extend([
        r"\end{tabular}}", r"\caption{" + CAPTION + " " + NOTE + "}",
        r"\label{tab:main_adaptive_zip}", r"\end{table*}",
    ])
    (OUT / "main_table_adaptive.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
