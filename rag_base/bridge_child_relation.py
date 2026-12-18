"""Select verbatim child evidence in the v8 pool. All modes share the same parent scores."""
from pathlib import Path
import re

import numpy as np

from rag_base.bridge_coverage import HEADING, terms
from rag_base.bridge_direct_evidence import DirectEvidenceRanker
from rag_base.bridge_evidence_groups import input_part, predicates
from rag_base.bridge_fact_spans import (
    AMOUNT, CONDITIONAL, NESTED_RATE, PART_TOTAL, PERCENT, YEAR, FactSpanConfig,
    anchors, evidence_needs, periods, spans, support_for, visible,
)
from rag_base.bridge_parent_navigation import ParentNavigationBridge


def windows(text, length=105, stride=72):
    tokens = list(re.finditer(r"\S+", text))
    if not tokens:
        return []
    last = max(0, len(tokens) - length)
    return [(tokens[i].start(), tokens[min(i + length, len(tokens)) - 1].end())
            for i in [*range(0, last, stride), last]]


def directed_roles(text):
    triples = [line.split(" | ") for line in text.strip().splitlines()]
    subjects = {s.casefold() for s, _, _ in triples}
    objects = {o.casefold() for _, _, o in triples}
    return {(p.casefold(), s.casefold() in objects, o.casefold() in subjects) for s, p, o in triples}


class ChildRelationBridge(ParentNavigationBridge):
    def __init__(self, *args):
        super().__init__(*args)
        self.ranker = DirectEvidenceRanker()

    def pack(self, parts):
        blocks, origins = [], []
        context = HEADING.rstrip()
        for cid, left, right in parts:
            source = Path(self.corpus.metadata[cid]["source_file"]).name
            body = self.corpus.chunks[cid][left:right]
            block = f"[Chunk C{cid} | {source}]\n{body}"
            proposal = HEADING + "\n\n---\n\n".join([*blocks, block])
            count = len(self.encoding.encode(proposal, disallowed_special=()))
            if count <= self.config.max_context_tokens:
                blocks.append(block)
                origins.append((cid, left, right))
                context = proposal
        if not origins:
            return None
        return context, len(self.encoding.encode(context, disallowed_special=())), origins

    def relation(self, query, enc, pool, examples):
        # Shortlist by the parent-adjusted child score and by each original query facet.
        order = np.argsort(-pool.relevance, kind="stable")
        shortlist = list(dict.fromkeys([*order[:12], *np.argmax(pool.support, axis=0)]))
        query_terms = terms(query)
        focus = re.split(r"(?<=[.!?])\s+|\n\s*\n", query.strip())[-1]
        weights = {k: v * (1 + (k in terms(focus))) for k, v in pool.weights.items()}
        roles = directed_roles(query) if examples and predicates(query) else None
        passages, parts, priors = [], [], []
        for pos in shortlist:
            cid = pool.ids[pos]
            body = self.corpus.chunks[cid]
            text = input_part(body) if examples else body
            candidates = windows(text)
            if not candidates:
                continue
            def anchor_weight(pair):
                words = terms(text[pair[0]:pair[1]]) & query_terms
                return sum(weights.get(w, 1) for w in sorted(words))
            start, end = max(candidates, key=anchor_weight)
            passages.append(text[start:end])
            parts.append((cid, 0, len(body)) if examples else (cid, start, end))
            priors.append(pool.relevance[pos])
        if roles:
            # A demonstration must preserve a predicate's direction and whether the
            # subject/object connects to another triple, including unseen entity names.
            direct = []
            for cid, _, _ in parts:
                train = input_part(self.corpus.chunks[cid])
                other = directed_roles(train) if predicates(train) else set()
                direct.append(len(roles & other) / max(1, len(roles | other)))
        else:
            # Keep both the case and the requested relation visible to the joint encoder.
            direct = self.ranker.scores([query] * len(parts), passages)
        utility = np.asarray(priors) * .35 + np.asarray(direct) * .65
        ranked = np.argsort(-utility, kind="stable")
        unique, seen = [], set()
        for j in ranked:
            cid, left, right = parts[j]
            snippet = self.corpus.chunks[cid][left:right]
            if snippet not in seen:
                unique.append(parts[j])
                seen.add(snippet)
            if len(unique) == (3 if examples else 8):
                break
        return self.pack(unique)

    def operation(self, query, pool, examples):
        if examples or not (PART_TOTAL.search(query) or CONDITIONAL.search(query)):
            return None
        cfg = FactSpanConfig()
        needs, _ = evidence_needs(query, [query], cfg)
        nested = len(needs) == 1 and needs[0].kind == "percent" and CONDITIONAL.search(query)
        if not nested and not (needs and all(n.minimum_values == 2 for n in needs)):
            return None
        best = {}
        for pos, cid in enumerate(pool.ids):
            body = self.corpus.chunks[cid]
            measure = PERCENT if nested else AMOUNT
            if len(measure.findall(body)) < 2:
                continue
            metadata = Path(self.corpus.metadata[cid]["source_file"]).stem
            dates = periods(metadata)
            inherited = (anchors(metadata), set(map(int, YEAR.findall(metadata))) |
                         {y for _, _, y in dates if y}, dates)
            for start, end, text in spans(body, cfg):
                if len(measure.findall(text)) < 2:
                    continue
                if nested:
                    link = NESTED_RATE.search(text)
                    rates = list(PERCENT.finditer(text))
                    if not link or not (rates[0].end() < rates[1].start() < link.end()):
                        continue
                elif not re.search(r"\b(?:including|contribut\w*|account\w* for|of which)\b", text, re.I):
                    continue
                for slot, align in support_for(text, inherited, needs, cfg):
                    # Prefer a tight complete statement to a longer adjacent sentence.
                    rank = (align + .1 * float(pool.relevance[pos]) - .002 * len(text.split()), -(end-start))
                    if slot not in best or rank > best[slot][0]:
                        best[slot] = rank, (cid, start, end)
        if len(best) != len(needs):
            return None
        parts = list(dict.fromkeys(best[i][1] for i in range(len(needs))))
        packed = self.pack(parts)
        return packed if packed and packed[2] == parts else None
