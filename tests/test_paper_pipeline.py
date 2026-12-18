import os
from unittest.mock import patch

import pytest

from benchmark.update_paper_main_table import (
    BASELINES,
    assert_published_baselines,
    bridge_rows,
    update_manuscript,
)
from rag_base.build_index import generate_abstracts_batch_concurrent


def _published_body() -> str:
    return r"""
\begin{tabular}{llccccccc}
\multirow{6}{*}{\textbf{AALCR}}
 & Naive RAG & 0.0890 & 0.0303 & 0.0812 & 0.0178 & 0.8244 & - \\
 & Raptor~\citep{raptor} & 0.1294 & 0.0533 & 0.1253 & 0.0381 & 0.8279 & - \\
 & Tree RAG & 0.1339 & 0.0501 & 0.1282 & 0.0298 & 0.8326 & 9.6377 \\
 & Graph RAG & 0.1307 & 0.0344 & 0.1259 & 0.0262 & 0.8332 & 10.2088 \\
 & Bridge RAG(Depth=1) & 0.1214 & 0.0393 & 0.1160 & 0.0390 & 0.8325 & 5.7162 \\
 & Bridge RAG(Depth=2) & 0.1437 & 0.0527 & 0.1365 & 0.0364 & 0.8402 & 5.7231 \\
 & Bridge RAG(Depth=3) & 0.1522 & 0.0495 & 0.1451 & 0.0429 & 0.8386 & 5.7564 \\
\hline
\multirow{6}{*}{\textbf{MedQA}}
 & Naive RAG & 0.3081 & 0.1529 & 0.3048 & 0.0679 & 0.8632 & - \\
 & Raptor~\citep{raptor} & 0.3382 & 0.1452 & 0.3225 & 0.0758 & 0.8672 & - \\
 & Tree RAG & 0.3498 & 0.1415 & 0.3466 & 0.0733 & 0.8698 & 8.7238 \\
 & Graph RAG & 0.3533 & 0.1412 & 0.3478 & 0.0698 & 0.8712 & 9.6782 \\
 & Bridge RAG(Depth=1) & 0.3501 & 0.1467 & 0.3452 & 0.0776 & 0.8741 & 5.0237 \\
 & Bridge RAG(Depth=2) & 0.3599 & 0.1430 & 0.3542 & 0.0722 & 0.8772 & 5.0354 \\
 & Bridge RAG(Depth=3) & 0.3884 & 0.1678 & 0.3805 & 0.0818 & 0.8784 & 5.0618 \\
\hline
\end{tabular}
"""


def _summary() -> dict:
    results = []
    for dataset, base in (("aalcr", 0.20), ("medqa", 0.40)):
        for depth in (1, 2, 3):
            offset = depth / 100
            results.append(
                {
                    "dataset": dataset,
                    "depth": depth,
                    "ROUGE-1": base + offset,
                    "ROUGE-2": base + offset + 0.01,
                    "ROUGE-L": base + offset + 0.02,
                    "BLEU": base + offset + 0.03,
                    "BERTScore": 0.90 + offset,
                    "平均检索时间(秒)": 4.0 + offset,
                }
            )
    return {"results": results}


def test_main_table_updates_only_bridge_values_and_recomputes_rowspans():
    source = _published_body()
    assert_published_baselines(source)
    updated = update_manuscript(source, bridge_rows(_summary()))

    for rows in BASELINES.values():
        for _, values in rows:
            for value in values:
                if value is not None:
                    assert f"{value:.4f}" in updated
    assert "0.1214" not in updated
    assert "0.3884" not in updated
    assert updated.count(r"\multirow{7}") == 2
    assert r"\textbf{0.2300}" in updated
    assert r"\textbf{0.4300}" in updated


def test_strict_llm_mode_never_writes_concatenation_fallback():
    with patch.dict(os.environ, {"BRIDGE_STRICT_LLM": "1"}):
        with patch(
            "rag_base.build_index.generate_abstract_with_llm",
            side_effect=RuntimeError("endpoint down"),
        ):
            with pytest.raises(RuntimeError, match="Strict LLM mode"):
                generate_abstracts_batch_concurrent(
                    [("first", "second")],
                    max_workers=1,
                    retry_times=0,
                )


def test_adaptive_main_table_has_one_ours_row_per_dataset():
    summary = _summary()
    summary["results"] = [dict(row, mode="adaptive") for row in summary["results"] if row["depth"] == 3]
    updated = update_manuscript(_published_body(), bridge_rows(summary))
    assert updated.count("Bridge RAG (Adaptive, Ours)") == 2
    assert updated.count(r"\multirow{5}") == 2
    assert "Depth=" not in updated
    assert_published_baselines(updated)

