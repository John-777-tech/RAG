"""Publish a separate main table with the validated cache-fix retrieval times."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
ORIGINAL = PROJECT / "outputs/same-api-100"
OUTPUT = PROJECT / "outputs/bridge-cache-fix"
METHODS = ["naive", "raptor", "tree", "graph", "bridge"]
NAMES = {"naive": "Naive RAG", "raptor": "RAPTOR", "tree": "Tree RAG", "graph": "Graph RAG", "bridge": "Bridge RAG (Adaptive, Ours)*"}
QUALITY = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph, Table, TableStyle
    import pdfplumber

    original_hashes = {str(p): digest(p) for p in ORIGINAL.iterdir() if p.is_file()}
    source = json.loads((ORIGINAL / "same_api_100_results.json").read_text())
    validation = json.loads((OUTPUT / "verification.json").read_text())
    assert validation["passed"] and validation["api_calls"] == 0
    fix = {row["dataset"]: row for row in validation["datasets"]}
    rows = {(row["dataset"], row["method"]): row for row in source["results"]}
    output_rows, body, styles, expected = [], [], [], []
    tex = [r"\begin{table*}[htbp]", r"\centering", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llcccccc}", r"\hline",
           r"Dataset & Method & ROUGE-1 & ROUGE-2 & ROUGE-L & BLEU & BERTScore & Retrieval Time (s) \\", r"\hline"]
    for dataset, display in [("aalcr", "AALCR"), ("medqa", "MedQA")]:
        assert fix[dataset]["identical_prompts"] == fix[dataset]["identical_diagnostics"] == 100
        values = []
        for method in METHODS:
            row = rows[dataset, method]
            assert row["samples"] == 100
            timing = fix[dataset]["after"]["total"] if method == "bridge" else row["serial_retrieval_replay"]["mean"]
            values.append([row["metrics"][metric] for metric in QUALITY] + [timing])
            output_rows.append({"dataset": dataset, "method": method, "samples": 100,
                                "metrics": {metric: row["metrics"][metric] for metric in QUALITY},
                                "retrieval_seconds": timing,
                                "timing_source": "cache-fix local replay" if method == "bridge" else "original same-API serial replay"})
        best = [(max if i < 5 else min)(v[i] for v in values) for i in range(6)]
        start = len(body) + 1
        tex.append(r"\multirow{5}{*}{" + display + "}")
        for j, (method, numbers) in enumerate(zip(METHODS, values)):
            formatted = [f"{value:.4f}" for value in numbers]
            expected.extend(formatted)
            body.append([display if j == 0 else "", NAMES[method], *formatted])
            cells = []
            for i, (value, text) in enumerate(zip(numbers, formatted)):
                if abs(value - best[i]) < 1e-10:
                    styles.append(("FONTNAME", (i + 2, start + j), (i + 2, start + j), "PaperSerifBold"))
                    cells.append(r"\textbf{" + text + "}")
                else:
                    cells.append(text)
            tex.append(" & " + NAMES[method] + " & " + " & ".join(cells) + r" \\")
        end = len(body)
        styles.extend([("SPAN", (0, start), (0, end)), ("FONTNAME", (0, start), (0, end), "PaperSerifBold"),
                       ("LINEBELOW", (0, end), (-1, end), .7, colors.black)])
        tex.append(r"\hline")

    note = ("All methods use deepseek-v4.1-flash, temperature 0, and the same fixed 100 questions per benchmark (MedQA seed 42). "
            "Retrieval includes Query encoding, search and complete Prompt assembly; warm serial replay excludes model/index loading, indexing and answer generation. "
            "<b>* Timing update:</b> only Ours retrieval time is replaced by the validated cache-fix replay. All answer-quality scores and baseline timings are retained from the completed same-API experiment. "
            "Before/after retrieval diagnostics and full Prompts matched for 200/200 validation questions; no new answer API calls were made. Replays were measured in separate runs on the same machine. "
            "Full source corpora; top-k 3; context cap 8,000 tokens. Tree/Graph are source-relation reimplementations; RAPTOR uses source-file UMAP/soft-GMM summary trees. Historical files are retained separately.")
    fonts = Path("/System/Library/Fonts/Supplemental")
    for name, file in [("PaperSerif", "Times New Roman.ttf"), ("PaperSerifBold", "Times New Roman Bold.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily("PaperSerif", normal="PaperSerif", bold="PaperSerifBold", italic="PaperSerif", boldItalic="PaperSerifBold")
    path = OUTPUT / "main_table_same_api_cache_fix.pdf"
    pdf = canvas.Canvas(str(path), pagesize=(1420, 620))
    pdf.setTitle("Same-API RAG results: updated Bridge RAG retrieval timing")
    table = Table([["Dataset", "Method", *QUALITY, "Retrieval Time (s)"]] + body,
                  colWidths=[100, 330, 125, 125, 125, 110, 155, 230], rowHeights=[36] + [30] * 10)
    table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "PaperSerif"), ("FONTSIZE", (0, 0), (-1, -1), 16),
                               ("FONTNAME", (0, 0), (-1, 0), "PaperSerifBold"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("ALIGN", (2, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 8),
                               ("LINEABOVE", (0, 0), (-1, 0), .9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), .7, colors.black), *styles]))
    _, height = table.wrap(1300, 500)
    table.drawOn(pdf, 60, 585 - height)
    caption = Paragraph("<b>Table 1.</b> Same-API results with updated Ours retrieval timing. Bold marks the best score / fastest retrieval per dataset.",
                        ParagraphStyle("caption", fontName="PaperSerif", fontSize=15, leading=19))
    _, h = caption.wrap(1300, 60)
    caption.drawOn(pdf, 60, 585 - height - 18 - h)
    paragraph = Paragraph(note, ParagraphStyle("note", fontName="PaperSerif", fontSize=12, leading=16))
    _, nh = paragraph.wrap(1300, 160)
    paragraph.drawOn(pdf, 60, 585 - height - 30 - h - nh)
    assert 585 - height - 30 - h - nh > 20
    pdf.showPage()
    pdf.save()

    tex += [r"\end{tabular}}", r"\caption{Same-API results on 100 questions per benchmark. Only Ours full retrieval timing is refreshed after the cache fix; quality scores and baseline timings are retained. Retrieval includes Query encoding, search and Prompt assembly, excluding indexing and answer generation.}",
            r"\label{tab:same_api_100_cache_fix}", r"\end{table*}"]
    path.with_suffix(".tex").write_text("\n".join(tex) + "\n")
    (OUTPUT / "table_data.json").write_text(json.dumps({"rows": output_rows, "quality_source": str(ORIGINAL / "same_api_100_results.json"),
                                                      "timing_update_source": str(OUTPUT / "verification.json"), "only_two_timing_cells_updated": True}, indent=2))
    with pdfplumber.open(path) as doc:
        assert len(doc.pages) == 1
        page = doc.pages[0]
        numbers = re.findall(r"\b\d+\.\d{4}\b", page.crop((60, 35, 1360, 371)).extract_text())
        assert Counter(numbers) == Counter(expected), (numbers, expected)
        assert all(0 <= char["x0"] < char["x1"] <= page.width and 0 <= char["top"] < char["bottom"] <= page.height for char in page.chars)
    assert all(digest(Path(file)) == value for file, value in original_hashes.items())
    (OUTPUT / "pdf_verification.json").write_text(json.dumps({"passed": True, "pages": 1, "numeric_cells_verified": len(expected),
                                                            "source_files_unchanged": len(original_hashes), "pdf_sha256": digest(path)}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
