"""Build the independent ZIP-path report and verify every printed statistic."""
import hashlib
import json
from pathlib import Path
import re
import shutil

import pdfplumber
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
RUN = ROOT / "work/zip_entity_fifo_study/full"
OUT = PROJECT / "outputs/bridge-zip-entity-comparison"
QUALITY = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore")
DATASETS = {"aalcr": "AALCR", "medqa": "MedQA"}
LABELS = {
    "tree_bfs": "Tree RAG (ZIP BFS)",
    "graph_entity": "Graph RAG (ZIP per-entity)",
    "tree": "Tree RAG (HNSW, retained)",
    "graph": "Graph RAG (HNSW, retained)",
    "recovery": "Bridge RAG (recovery, retained)",
}


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    full = load(RUN / "report.json")
    assert full["passed"] and full["successful_answers"] == 400
    assert full["model"] == "deepseek-v4.1-flash"
    original_smoke = load(ROOT / "work/zip_entity_study/smoke/report.json")
    fifo_smoke = load(ROOT / "work/zip_entity_fifo_study/smoke/report.json")
    assert original_smoke["passed"] and fifo_smoke["passed"]
    for path, digest in full["identity"]["sources"].items():
        assert sha(ROOT / path) == digest
    new = {(row["dataset"], row["method"]): row for row in full["results"]}
    assert set(new) == {(d, m) for d in DATASETS for m in ("tree_bfs", "graph_entity")}
    baseline_path = PROJECT / "outputs/same-api-100/same_api_100_results.json"
    recovery_path = PROJECT / "outputs/bridge-exact-recovery/full_report.json"
    baseline = {(row["dataset"], row["method"]): row for row in load(baseline_path)["results"]}
    bridge = {row["dataset"]: row for row in load(recovery_path)["datasets"] if row["variant"] == "exact"}
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for dataset in DATASETS:
        for method, label in LABELS.items():
            if (dataset, method) in new:
                row = new[dataset, method]
                seconds = row["retrieval"]
                path = Path(row["prediction_file"])
                predictions = load(path)
                prepared = {record["task_id"]: record for record in load(RUN / f"{dataset}_prepared.json")["rows"]}
                cohort = load(ROOT / f"work/same_api_100/full_{dataset}_100_manifest.json")
                assert len(predictions) == len(cohort) == 100
                for i, (answer, item) in enumerate(zip(predictions, cohort)):
                    assert answer["question"] == item.get("prompt", item.get("question"))
                    assert answer["expected_answer"] == item.get("answer", item.get("expected_answer"))
                    assert answer["question_index"] == i and answer["answer"].strip()
                    assert answer["model"] == answer["response_model"] == full["model"]
                    original = prepared[answer["task_id"]]
                    assert answer["prompt_sha256"] == original["prompt_sha256"] == hashlib.sha256(original["prompt"].encode()).hexdigest()
                shutil.copy2(path, OUT / path.name)
                source = "New ZIP-path run"
            elif method == "recovery":
                row = bridge[dataset]
                seconds = {"mean": row["serial_mean"], "p95": row["serial_p95"]}
                source = "Retained same-API Bridge recovery run"
            else:
                row = baseline[dataset, method]
                seconds = row["serial_retrieval_replay"]
                source = "Retained same-API HNSW study"
            assert row["samples"] == 100
            summary.append({
                "dataset": dataset, "method": method, "label": label, "source": source, "samples": 100,
                "metrics": {key: row["metrics"][key] for key in QUALITY},
                "mean_ms": seconds["mean"] * 1000, "p95_ms": seconds["p95"] * 1000,
            })
    (OUT / "comparison_results.json").write_text(json.dumps({
        "model": full["model"], "new_formal_answers": full["successful_answers"],
        "rows": summary, "zip_study": full,
        "reference_queue_smoke": original_smoke["results"], "serial_queue_smoke": fifo_smoke["results"],
        "retained_input_sha256": {str(path): sha(path) for path in (baseline_path, recovery_path)},
    }, indent=2, ensure_ascii=False) + "\n")
    render(summary, new, full["index"], original_smoke, fifo_smoke)
    print("Published and verified four ZIP-path prediction files and comparison PDF.")


def render(summary, new, indexes, original_smoke, fifo_smoke):
    fonts = Path("/System/Library/Fonts/Supplemental")
    pdfmetrics.registerFont(TTFont("Paper", str(fonts / "Times New Roman.ttf")))
    pdfmetrics.registerFont(TTFont("PaperBold", str(fonts / "Times New Roman Bold.ttf")))
    pdfmetrics.registerFontFamily("Paper", normal="Paper", bold="PaperBold")
    width, height, margin = 1240, 720, 50
    available = width - 2 * margin
    path = OUT / "zip_tree_graph_comparison.pdf"
    pdf = canvas.Canvas(str(path), pagesize=(width, height))
    pdf.setTitle("Bridge RAG comparison with ZIP entity search")
    navy = colors.HexColor("#152b42")
    rule = colors.HexColor("#bdcbd9")
    shade = colors.HexColor("#eaf1f7")
    checks = []

    def title(name, subtitle, page_number):
        pdf.setFillColor(navy)
        pdf.setFont("PaperBold", 27)
        pdf.drawString(margin, height - 53, name)
        pdf.setFont("Paper", 15)
        pdf.drawString(margin, height - 78, subtitle)
        pdf.setStrokeColor(rule)
        pdf.line(margin, 42, width - margin, 42)
        pdf.setFont("Paper", 11)
        pdf.drawString(margin, 23, "Fixed AALCR100 and MedQA100  /  deepseek-v4.1-flash")
        pdf.drawRightString(width - margin, 23, str(page_number))
        return height - 105

    def para(text, top):
        paragraph = Paragraph(text, ParagraphStyle("note", fontName="Paper", fontSize=13, leading=17, textColor=navy))
        _, h = paragraph.wrap(available, height)
        assert top - h > 45
        paragraph.drawOn(pdf, margin, top - h)
        return top - h - 12

    def table(headers, rows, cols, top, *, colored=(), separators=()):
        grid = Table([headers, *rows], colWidths=cols, rowHeights=[34] + [29] * len(rows))
        grid.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), "Paper"), ("FONTNAME", (0, 0), (-1, 0), "PaperBold"),
            ("TEXTCOLOR", (0, 0), (-1, -1), navy), ("FONTSIZE", (0, 0), (-1, -1), 14),
            ("BACKGROUND", (0, 0), (-1, 0), shade),
            ("ALIGN", (2, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("LINEBELOW", (0, 0), (-1, 0), .8, rule), ("LINEBELOW", (0, -1), (-1, -1), .8, rule),
            *[("BACKGROUND", (0, i), (-1, i), colors.HexColor("#eef6f1")) for i in colored],
            *[("LINEBELOW", (0, i), (-1, i), .8, rule) for i in separators],
        ]))
        w, h = grid.wrap(available, height)
        assert w <= available and top - h > 45
        grid.drawOn(pdf, margin, top - h)
        checks.append((pdf.getPageNumber(), (margin, height - top, margin + w, height - top + h),
                       [value for row in rows for value in row if re.fullmatch(r"\d+\.\d+", value)]))
        return top - h - 19

    y = title("Tree and Graph RAG with ZIP entity search", "Same API and fixed questions | 400 new answers", 1)
    body = [
        [DATASETS[row["dataset"]] if i % 5 == 0 else "", row["label"],
         *[f"{row['metrics'][key]:.4f}" for key in QUALITY], f"{row['mean_ms']:.2f}", f"{row['p95_ms']:.2f}"]
        for i, row in enumerate(summary)
    ]
    y = table(["Dataset", "Method", *QUALITY, "Mean (ms)", "p95 (ms)"], body,
              [88, 270, 105, 105, 105, 86, 109, 130, 137], y, colored=(1, 2, 6, 7), separators=(5,))
    y = para(
        "<b>Green rows</b> use newly generated answers, 100 per method and dataset. HNSW and Bridge rows retain the prior DeepSeek studies. "
        "The timing boundary is identical: query encoding, usable evidence retrieval, and full Prompt assembly. All retrieval timings are warm, serial and local. "
        "Offline index setup and API generation are excluded. Retained rows come from separate runs, so cache conditions can differ.",
        y,
    )
    y = para(
        "The new runs reuse only source-backed relations from the HNSW study. They retain the same question sets, raw corpus, top three raw chunks, answer instructions, and 8,000-token context limit. "
        "The ZIP's original relation CSVs and original run logs were unavailable. No measurements from the original paper's seconds-level table were substituted.",
        y,
    )
    para(
        "<b>Published reference.</b> Bridge-RAG, arXiv:2603.26668v2, Table 1 reports Tree and Graph means of 9.6377 and 10.2088 s on AALCR, "
        "and 8.7238 and 9.6782 s on MedQA. The paper used Doubao and 1,000 MedQA questions. "
        "Those times are historical references with an unverified implementation and timer configuration.",
        y,
    )
    pdf.showPage()

    y = title("Where the retrieval time goes", "New ZIP-path results, mean milliseconds per question", 2)
    body = []
    fields = ("encode_s", "dense_s", "ner_s", "lookup_s", "context_rank_s", "prompt_s")
    for (dataset, method), row in new.items():
        work = row["query_work"]
        body.append([DATASETS[dataset], LABELS[method], *[f"{row['stage_mean_seconds'][key] * 1000:.2f}" for key in fields],
                     f"{work['queries_with_entity_hits']}/100"])
    y = table(["Dataset", "Method", "Query encode", "Raw chunks", "NER", "Lookup", "Context rank", "Prompt", "Entity hits"],
              body, [88, 270, 115, 115, 98, 98, 120, 115, 116], y, separators=(2,))
    y = para(
        "<b>Tree, ZIP method 1.</b> Use source-to-parent edges and the ZIP root rule. For each tree, run the English spaCy pipeline, then call the ZIP's BFS search on every recognized entity. "
        "Use the ZIP's default tree setting of 50, which can append 51 trees because it tests the limit after appending. Root order is seeded. Unused Bloom filters are omitted. "
        "The formal run uses SimpleQueue in the original BFS to avoid extra locking overhead. The five-question smoke per dataset matched every full Prompt from the original queue.",
        y,
    )
    med = indexes["medqa"][""]
    y = para(
        f"The MedQA forest covers {med['tree_unique_nodes']:,} distinct names out of {med['entity_names']:,} source-graph entities. "
        "A query with no matched tree or graph node still receives the three raw chunks, as in the ZIP. The last column counts questions that matched at least one entity node.",
        y,
    )
    y = para(
        "<b>Graph, ZIP method 9.</b> Run spaCy once, then execute one jieba/TF-IDF and sklearn cosine nearest-neighbor query per recognized entity. "
        "The sparse sklearn index uses brute force. Expand the chosen node's immediate neighbors. Both methods use the ZIP context reranker, which encodes the query and all entity contexts again.",
        y,
    )
    y = para(
        "The spaCy matcher uses the original LOWER token-sequence rules stored in a phrase trie. The adapter keeps per-question counters, assigns AALCR relations to the provided source scope, "
        "and passes retrieved evidence to the common English Prompt. These choices preserve the lookup mechanism and align the benchmark inputs. "
        "NER, lookup and context ranking are nested within the entity stage.",
        y,
    )
    rows = []
    for dataset, label in DATASETS.items():
        locked, serial = [
            next(x["retrieval"]["mean"] for x in report["results"] if x["dataset"] == dataset and x["method"] == "tree_bfs")
            for report in (original_smoke, fifo_smoke)
        ]
        rows.append([label, "Tree queue smoke", f"{locked:.3f}", f"{serial:.3f}"])
    y = table(["Dataset", "Diagnostic", "ZIP locking Queue (s)", "Serial SimpleQueue (s)"],
              rows, [88, 270, 390, 387], y)
    para("Five questions per dataset and queue. Timing is descriptive across the two smoke runs. All 20 Tree and Graph Prompts match between the two versions.", y)
    pdf.save()

    with pdfplumber.open(path) as document:
        assert len(document.pages) == 2
        for number, bounds, expected in checks:
            values = re.findall(r"(?<![\d.])\d+\.\d+(?![\d.])", document.pages[number - 1].crop(bounds).extract_text())
            assert values == expected, (number, values, expected)
        for page in document.pages:
            assert all(0 <= c["x0"] <= c["x1"] <= width and 0 <= c["top"] <= c["bottom"] <= height for c in page.chars)


if __name__ == "__main__":
    main()
