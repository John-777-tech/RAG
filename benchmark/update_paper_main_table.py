#!/usr/bin/env python
"""Replace only Bridge-RAG values in the paper main table.

Baseline numbers are asserted against the published table before any write.
Bold formatting is recomputed because the best row can change.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


METRICS = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore", "Retrieval Time (s)"]
BASELINES = {
    "aalcr": [
        ("Naive RAG", [0.0890, 0.0303, 0.0812, 0.0178, 0.8244, None]),
        (r"Raptor~\citep{raptor}", [0.1294, 0.0533, 0.1253, 0.0381, 0.8279, None]),
        ("Tree RAG", [0.1339, 0.0501, 0.1282, 0.0298, 0.8326, 9.6377]),
        ("Graph RAG", [0.1307, 0.0344, 0.1259, 0.0262, 0.8332, 10.2088]),
    ],
    "medqa": [
        ("Naive RAG", [0.3081, 0.1529, 0.3048, 0.0679, 0.8632, None]),
        (r"Raptor~\citep{raptor}", [0.3382, 0.1452, 0.3225, 0.0758, 0.8672, None]),
        ("Tree RAG", [0.3498, 0.1415, 0.3466, 0.0733, 0.8698, 8.7238]),
        ("Graph RAG", [0.3533, 0.1412, 0.3478, 0.0698, 0.8712, 9.6782]),
    ],
}


def bridge_rows(summary: dict) -> dict[str, list[tuple[str, list[float]]]]:
    output = {"aalcr": [], "medqa": []}
    adaptive = any(row.get("mode") == "adaptive" for row in summary["results"])
    for row in summary["results"]:
        dataset = row["dataset"].lower()
        values = [
            row["ROUGE-1"], row["ROUGE-2"], row["ROUGE-L"], row["BLEU"],
            row["BERTScore"], row["平均检索时间(秒)"],
        ]
        if any(value is None for value in values):
            raise ValueError(f"Incomplete metrics for {dataset}")
        if adaptive and row.get("mode") != "adaptive":
            raise ValueError("Cannot mix adaptive main results and fixed-depth ablations")
        method = "Bridge RAG (Adaptive, Ours)" if adaptive else f"Bridge RAG(Depth={row['depth']})"
        output[dataset].append((method, values))
    for dataset in output:
        if not adaptive:
            output[dataset].sort(key=lambda item: int(re.search(r"\d+", item[0]).group()))
        expected = 1 if adaptive else 3
        if len(output[dataset]) != expected:
            raise ValueError(f"Expected {expected} Bridge rows for {dataset}, found {len(output[dataset])}")
    return output


def assert_published_baselines(source: str) -> None:
    for rows in BASELINES.values():
        for _, values in rows:
            for value in values:
                if value is not None and f"{value:.4f}" not in source:
                    raise ValueError(f"Published baseline value {value:.4f} is missing; refusing to edit")


def render_dataset(dataset: str, bridges: list[tuple[str, list[float]]]) -> str:
    rows = BASELINES[dataset] + bridges
    best = []
    for metric_index in range(6):
        numeric = [values[metric_index] for _, values in rows if values[metric_index] is not None]
        best.append(min(numeric) if metric_index == 5 else max(numeric))

    rendered = [rf"\multirow{{{len(rows)}}}{{*}}{{\textbf{{{'AALCR' if dataset == 'aalcr' else 'MedQA'}}}}}"]
    for method, values in rows:
        cells = []
        for index, value in enumerate(values):
            if value is None:
                cells.append("-")
            else:
                text = f"{value:.4f}"
                cells.append(rf"\textbf{{{text}}}" if abs(value - best[index]) < 5e-8 else text)
        rendered.append(" & " + method + " & " + " & ".join(cells) + r"  \\")
    return "\n".join(rendered)


def standalone_table(bridges: dict) -> str:
    return "\n".join(
        [
            r"\begin{table*}[htbp]",
            r"\centering",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llcccccc}",
            r"\hline",
            r"\textbf{Dataset} & \textbf{Method} & \textbf{ROUGE-1} & \textbf{ROUGE-2} & \textbf{ROUGE-L} & \textbf{BLEU} & \textbf{BERTScore} & \textbf{Retrieval Time (s)} \\",
            r"\hline",
            render_dataset("aalcr", bridges["aalcr"]),
            r"\hline",
            render_dataset("medqa", bridges["medqa"]),
            r"\hline",
            r"\end{tabular}%",
            r"}",
            r"\caption{Main results on the benchmarks. Bold marks the best performance per dataset.}",
            r"\label{tab:combined_evaluation}",
            r"\end{table*}",
            "",
        ]
    )


def update_manuscript(source: str, bridges: dict) -> str:
    pattern = re.compile(
        r"\\multirow\{[567]\}\{\*\}\{\\textbf\{AALCR\}\}.*?"
        r"(?=\\hline\s*\\end\{tabular\})",
        re.DOTALL,
    )
    replacement = (
        render_dataset("aalcr", bridges["aalcr"])
        + "\n\\hline\n"
        + render_dataset("medqa", bridges["medqa"])
        + "\n"
    )
    updated, count = pattern.subn(lambda _: replacement, source, count=1)
    if count != 1:
        raise ValueError("Could not locate the published main-table body")
    return updated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--manuscript", type=Path)
    parser.add_argument("--output-table", type=Path, required=True)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    bridges = bridge_rows(summary)
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    args.output_table.write_text(standalone_table(bridges), encoding="utf-8")
    if args.manuscript:
        source = args.manuscript.read_text(encoding="utf-8")
        assert_published_baselines(source)
        args.manuscript.write_text(update_manuscript(source, bridges), encoding="utf-8")


if __name__ == "__main__":
    main()
