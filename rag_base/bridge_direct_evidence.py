"""Apply a local passage ranker to repair evidence in a frozen Bridge pool."""

from dataclasses import dataclass, replace
from pathlib import Path
import re

import numpy as np

from rag_base.bridge_coverage import terms
from rag_base.bridge_evidence_repair import repair_evidence


RANKER_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
RANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RANKER_DIR = Path(__file__).resolve().parents[1] / "work/evidence-ranker" / RANKER_REVISION
COMPARISON = re.compile(r"\b(?:compared (?:with|to)|relative to|versus|whereas|as a (?:percentage|proportion|fraction|share|ratio)\b[^?;,]*?\bof)\b", re.I)
ACTION = re.compile(r"\b(?:report|provide|state|identify|give|calculate|determine|find)\s+", re.I)
MULTIPLE = re.compile(r"\b(?:each|both|across|respectively|compared|difference|spread|whereas|versus|percentage of)\b", re.I)
MEASUREMENT = re.compile(r"(?:[$€£]\s*\d[\d,.]*|\b\d+(?:[.,]\d+)*\s*(?:%|percent(?:age points?)?\b|[mbt]illion\b))",
                         re.I)


@dataclass(frozen=True)
class DirectEvidenceConfig:
    facet_candidates: int = 14
    minimum_support: float = 0.50
    minimum_improvement: float = 0.10
    window_words: int = 96
    window_stride: int = 64
    input_tokens: int = 224
    batch_size: int = 24
    independent_support: float = 0.70


class DirectEvidenceRanker:
    def __init__(self, config=DirectEvidenceConfig(), directory=RANKER_DIR):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True).eval()

    def scores(self, asks, passages):
        import torch

        config = self.config
        # Keep all short queries and preserve both ends of unusually long ones.
        short = {}
        for ask in dict.fromkeys(asks):
            ids = self.tokenizer.encode(ask, add_special_tokens=False)
            short[ask] = ask if len(ids) <= 96 else self.tokenizer.decode(ids[:64] + ids[-32:])
        results = []
        with torch.inference_mode():
            for start in range(0, len(asks), config.batch_size):
                end = start + config.batch_size
                features = self.tokenizer([short[ask] for ask in asks[start:end]], passages[start:end],
                                          padding=True, truncation="only_second", max_length=config.input_tokens,
                                          return_tensors="pt")
                logits = self.model(**features).logits.reshape(-1)
                results.extend(logits.sigmoid().tolist())
        scores = np.asarray(results)
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite direct evidence scores")
        return scores


def evidence_windows(body, config):
    words = body.split()
    last = max(0, len(words) - config.window_words)
    starts = list(range(0, last, config.window_stride)) + [last]
    return [" ".join(words[start:start + config.window_words]) for start in starts]


def best_window(windows, anchors, weights):
    scores = [sum(weights.get(word, 1.0) for word in sorted(anchors & terms(span))) for span in windows]
    return windows[int(np.argmax(scores))]


def comparison_facets(facets, limit=4):
    """Separate an explicit comparison into the evidence requested for each side."""
    focused = []
    for facet in facets:
        halves = COMPARISON.split(facet, maxsplit=1)
        if len(halves) != 2:
            continue
        left, right = halves
        left = ACTION.split(left)[-1].strip(" ,.")
        right = right.strip(" ,.?")
        if min(len(terms(left)), len(terms(right))) >= 3:
            focused.extend((left, f"What evidence is reported for {right}?"))
    return list(dict.fromkeys(focused))[:limit]


def direct_support(query, facets, candidates, selected, ranker):
    """Score promising original passages against the whole query and its aspects."""
    config = ranker.config
    focused = comparison_facets(facets)
    dimensions = (query, *facets, *focused)
    cheap_scores = np.column_stack((candidates.relevance, candidates.support))
    asks, passages, locations = [], [], []
    windows = {}
    inspected = {}
    scheduled = set()
    for column, facet in enumerate(dimensions):
        if facet in scheduled:
            continue
        scheduled.add(facet)
        anchors = terms(facet)
        if column < cheap_scores.shape[1]:
            early = cheap_scores[:, column]
        else:
            lexical = np.asarray([sum(candidates.weights.get(t, 1.0) for t in sorted(doc & anchors))
                                  for doc in candidates.documents])
            early = lexical / max(1.0, lexical.max()) + 0.25 * candidates.relevance
        ranked = np.argsort(-early, kind="stable")
        shortlist = sorted(set(ranked[:config.facet_candidates]) | set(selected))
        for pos in shortlist:
            if pos not in windows:
                body = candidates.blocks[pos].partition("\n")[2]
                windows[pos] = evidence_windows(body, config)
            span = best_window(windows[pos], anchors, candidates.weights)
            inspected[pos, column] = span
            asks.append(facet)
            passages.append(span)
            locations.append((pos, column))
    scores = np.zeros((len(candidates.ids), len(dimensions)), dtype=np.float32)
    for (pos, column), value in zip(locations, ranker.scores(asks, passages), strict=True):
        scores[pos, column] = value
    for column, facet in enumerate(dimensions):
        original = dimensions.index(facet)
        if original != column:
            scores[:, column] = scores[:, original]
    aspect_columns = [column for column, facet in enumerate(dimensions) if dimensions.index(facet) == column]
    independent = np.zeros(len(candidates.ids), dtype=np.float32)
    if MULTIPLE.search(query):
        # A matching percentage or amount provides another piece of a multi-part
        # answer even when another span already has the highest relevance score.
        current_amounts = set()
        for pos in selected:
            current_amounts.update(value.casefold().replace(" ", "")
                                   for value in MEASUREMENT.findall(candidates.blocks[pos]))
        for (pos, column), span in inspected.items():
            score = scores[pos, column]
            if score < config.independent_support:
                continue
            amounts = {value.casefold().replace(" ", "") for value in MEASUREMENT.findall(span)}
            if amounts - current_amounts:
                independent[pos] = max(independent[pos], score)
        if independent.any():
            scores = np.column_stack((scores, independent))
            aspect_columns.append(scores.shape[1] - 1)
    return scores[:, aspect_columns]


def repair_direct_evidence(query, facets, candidates, initial, encoding, budget, repair, ranker):
    """Use local query–passage interaction to gate adds and protect stronger evidence."""
    support = direct_support(query, facets, candidates, initial[0], ranker)
    ranked = replace(candidates, relevance=support[:, 0], support=support[:, 1:])
    result, diagnostics = repair_evidence(
        ranked, initial, encoding, budget, repair, minimum_support=ranker.config.minimum_support,
        minimum_improvement=ranker.config.minimum_improvement,
    )
    diagnostics.update(direct_support_before=float(support[initial[0]].max(axis=0).mean()),
                       direct_support_after=float(support[result[0]].max(axis=0).mean()))
    return result, diagnostics
