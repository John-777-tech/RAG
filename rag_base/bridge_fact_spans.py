"""Bind omitted evidence requirements to verbatim spans from an existing pool."""

from dataclasses import dataclass, replace
import re

from nltk.stem import PorterStemmer

from rag_base.bridge_coverage import HEADING, terms


SEPARATOR = "\n\n---\n\n"
LINK = re.compile(r"(?<=\])\((?:https?://|mailto:)[^\n)]*\)", re.I)
BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z*#“])|\n\s*\n|\n(?=\s*(?:[-*] +|#{1,6} ))")
COMPARISON = re.compile(r"\b(?:compared (?:to|with)|relative to|versus|whereas|vs\.)\s+", re.I)
BETWEEN = re.compile(r"\b(?:between|both)\s+([^?;,]+?)\s+and\s+([^?;,]+)", re.I)
UNRESOLVED_COMPARISON = re.compile(r"\b(?:compare|comparison|contrast|difference between|both companies|both periods)\b",
                                   re.I)
PART_TOTAL = re.compile(r"\bas a (?:percentage|share|proportion|ratio|fraction)\b[^?;,]*?\bof\b", re.I)
SCOPE = re.compile(r"\b(?:attributable to|restricted to|limited to|among)\s+([^,;.?!]+)", re.I)
NUMERIC_ASK = re.compile(r"\b(?:how many|how much|(?:what|which) (?:was |is |were |are |would be )?(?:the )?"
                         r"(?:percentage|proportion|share|amount|rate|ratio|spread|difference|total|number|count|"
                         r"margin|revenue|price|value|size)|nearest (?:whole |round )?number|decimal places?)\b", re.I)
CURRENCY_METRIC = re.compile(r"\b(?:revenue|cost|profit|earnings|income|expense|cash|debt|price|sales|ebitda|spending)\b", re.I)
PERCENT_ASK = re.compile(r"\b(?:percent(?:age)?|proportion|share|margin)\b", re.I)
PERIOD = re.compile(r"\b(?:(?P<before>[1-4])(?P<kind>[qh])(?:\s*'?(?P<short>20\d{2}|\d{2})(?!\d))?"
                    r"|(?P<kind2>[qh])(?P<after>[1-4])(?:\s*'?(?P<long>20\d{2}|\d{2})(?!\d))?"
                    r"|(?P<ordinal>first|second|third|fourth)\s+(?P<name>quarter|half)"
                    r"(?:\s+of\s+(?P<year>20\d{2}))?)\b", re.I)
PERIOD_LIST = re.compile(r"\b(?:each|every|both|per|across)\b[^.!?;]{0,20}\bquarters?\b", re.I)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
AMOUNT = re.compile(r"[$€£]\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|trillion)\b)?", re.I)
PERCENT = re.compile(r"\b\d+(?:[.,]\d+)*\s*(?:%|percent(?:age points?)?\b)", re.I)
CONDITIONAL = re.compile(r"\b(?:percentage|share|proportion)\s+of\b[^?]*\b(?:who|that|which)\b", re.I)
NESTED_RATE = re.compile(r"\b(?:of|among)\s+(?:them|those|these|whom|which|that group)\b", re.I)
COUNT = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+(?:\.\d+)?\s*"
                   r"(?:thousand|million|billion|trillion|places|years|months|people|customers|users|shares)\b", re.I)
NAMES = re.compile(r"\b[A-Z][A-Za-z&/-]*\s+(?:[A-Z][A-Za-z&/-]*\s*){1,3}")
STEM = PorterStemmer()
ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4}
GENERIC = frozenset("answer document evidence example give list state provide report question based provided "
                    "shown information according consider nearest whole number calculate determine analyst "
                    "manager percent percentage proportion share ratio approximate actual compared comparison "
                    "first second third fourth quarter half month year each latest known value fiscal fy "
                    "difference compare comparison contrast".split())
ALIASES = {
    "customer": "consumer", "customers": "consumer", "consumers": "consumer",
    "megawatt": "power", "megawatts": "power", "kilowatt": "power", "watts": "power",
    "booking": "contract", "bookings": "contract", "contracts": "contract",
    "purchased": "buy", "purchases": "buy", "buying": "buy", "bought": "buy",
}
LINK_WORDS = ("http", "https", "www")


@dataclass(frozen=True)
class FactSpanConfig:
    max_span_words: int = 86
    numeric_alignment: float = 0.39
    textual_alignment: float = 0.58
    max_facets: int = 6


@dataclass(frozen=True)
class Need:
    anchors: frozenset
    objects: tuple
    kind: str
    minimum_values: int = 1
    period: tuple | None = None
    years: frozenset = frozenset()
    scope: frozenset = frozenset()


@dataclass(frozen=True)
class Span:
    position: int
    start: int
    end: int
    block: str
    support: frozenset
    score: float


def visible(text):
    return LINK.sub(lambda match: " " * len(match[0]), text)


def anchors(text):
    return frozenset(STEM.stem(ALIASES.get(word, word)) for word in terms(text)
                     if len(word) > 2 and word not in GENERIC and not word.isdecimal()
                     and not word.startswith(LINK_WORDS) and not any(char.isdecimal() for char in word))


def names(text):
    return tuple(dict.fromkeys(value for match in NAMES.finditer(text)
                               if len(value := anchors(match[0])) >= 2))


def periods(text):
    found = set()
    for match in PERIOD.finditer(text):
        unit = (match["kind"] or match["kind2"] or match["name"][0]).lower()
        number = int(match["before"] or match["after"] or ORDINAL.get((match["ordinal"] or "").lower(), 0))
        year = match["short"] or match["long"] or match["year"]
        found.add((unit, number, (2000 + int(year) if len(year) == 2 else int(year)) if year else None))
    return found


def evidence_needs(query, facets, config):
    measures = [text for text in facets if NUMERIC_ASK.search(text) or PART_TOTAL.search(text)]
    focus = max(measures, key=len) if measures else query
    numeric = bool(NUMERIC_ASK.search(query) or PART_TOTAL.search(query))
    ratio_of_total = bool(PART_TOTAL.search(focus))
    kind = ("money" if CURRENCY_METRIC.search(focus) and (ratio_of_total or not PERCENT_ASK.search(focus))
            else "percent" if PERCENT_ASK.search(focus) else "count") if numeric else "text"
    dates = periods(query)
    if PERIOD_LIST.search(query):
        dates |= {("q", 2 * half - offset, year) for unit, half, year in dates if unit == "h" and half <= 2
                  for offset in (0, 1)}
    quarters = sorted((p for p in dates if p[0] == "q"), key=lambda p: (p[2] or 0, p[1]))
    specific = set(quarters)
    quarters = [p for p in quarters if p[2] is not None or not any(
        other[:2] == p[:2] and other[2] is not None for other in specific
    )]
    requested_years = frozenset(map(int, YEAR.findall(focus)))
    shared = names(query)
    required_values = 2 if ratio_of_total and kind == "money" else 1
    group = SCOPE.search(PART_TOTAL.split(focus, maxsplit=1)[0])
    base = Need(anchors(focus), shared, kind, required_values, years=requested_years,
                scope=anchors(group[1]) if group else frozenset())
    for facet in facets:
        match = COMPARISON.search(facet)
        contrast = BETWEEN.search(facet)
        if match or contrast:
            sides = [facet[:match.start()], facet[match.end():]] if match else list(contrast.groups())
            operands = [anchors(side) for side in sides]
            first, second = operands
            if first - second and second - first:
                shared_period = quarters[0] if len(quarters) == 1 else None
                return [replace(base, anchors=base.anchors | words, objects=names(side) or shared,
                                scope=base.scope | (words - other), period=shared_period)
                        for side, words, other in zip(sides, operands, (second, first), strict=True)], True
    if numeric and len(quarters) >= 2:
        return [replace(base, period=period, years=frozenset()) for period in quarters[:config.max_facets]], True
    if UNRESOLVED_COMPARISON.search(query):
        return [], True
    if numeric:
        return [replace(base, period=quarters[0] if quarters else None)], False
    aspects = list(dict.fromkeys(anchors(facet) for facet in facets if len(anchors(facet)) >= 3))
    return [replace(base, anchors=aspect) for aspect in (aspects or [base.anchors])[:config.max_facets]
            if len(aspect) >= 3], False


def spans(body, config):
    analysis = visible(body)
    cuts = [0, *(match.end() for match in BREAK.finditer(analysis)), len(body)]
    for i, start in enumerate(cuts[:-1]):
        for end in cuts[i + 1:i + 3]:
            if not 4 <= len(analysis[start:end].split()) <= config.max_span_words:
                continue
            left = start + len(body[start:end]) - len(body[start:end].lstrip())
            right = start + len(body[start:end].rstrip())
            yield left, right, analysis[left:right]


def support_for(text, inherited, needs, config):
    words = anchors(text)
    bound = []
    seen_periods = periods(text)
    known_years = frozenset(map(int, YEAR.findall(text)))
    evidence_years = known_years or inherited[1]
    for i, need in enumerate(needs):
        intersection = words & need.anchors
        if (len(intersection) < 3 or len(words & need.scope) < min(2, len(need.scope)) or
            (need.objects and not any(obj <= (words | inherited[0]) for obj in need.objects))):
            continue
        alignment = len(intersection) / min(12, len(need.anchors))
        if need.period is not None:
            kind, number, year = need.period
            if not any((k, n) == (kind, number) and (year is None or y == year or (
                y is None and year in evidence_years
            )) for k, n, y in seen_periods or inherited[2]):
                continue
        if need.years and not need.years & evidence_years:
            continue
        pattern = {"money": AMOUNT, "percent": PERCENT, "count": COUNT}.get(need.kind)
        if pattern is not None:
            # Part-to-total comparisons take both quantities from the same statement.
            if need.minimum_values > 1 and "total" not in terms(text):
                continue
            if alignment < config.numeric_alignment or len(set(pattern.findall(text))) < need.minimum_values:
                continue
        elif alignment < config.textual_alignment or len(words - need.anchors) < 3:
            continue
        bound.append((i, alignment))
    return bound


def repair_fact_spans(query, facets, candidates, initial, encoding, budget, config, source_files):
    needs, paired = evidence_needs(query, facets, config)
    selected, context, tokens = initial
    if not needs:
        return initial, diagnostics(set(), set(), needs, [], 0)
    selected_blocks = context.removeprefix(HEADING).split(SEPARATOR)
    assert len(selected) == len(selected_blocks)
    options, existing = [], []
    nested = []
    conditional = len(needs) == 1 and needs[0].kind == "percent" and CONDITIONAL.search(query)
    for pos, block in enumerate(candidates.blocks):
        header, _, body = block.partition("\n")
        metadata = visible(body) + "\n" + source_files[pos]
        dates = periods(metadata)
        inherited = (anchors(metadata), frozenset(map(int, YEAR.findall(metadata))) |
                     frozenset(year for _, _, year in dates if year is not None), dates)
        if pos in selected:
            old_body = selected_blocks[selected.index(pos)].partition("\n")[2]
            support = set()
            for start, end, text in spans(old_body, config):
                hits = support_for(text, inherited, needs, config)
                support.update(slot for slot, _ in hits)
                if conditional and hits and NESTED_RATE.search(text) and len(PERCENT.findall(text)) >= 2:
                    nested.append(Span(pos, start, end, header + "\n" + old_body[start:end],
                                       frozenset({0}), max(score for _, score in hits)))
            existing.append((pos, frozenset(support)))
            continue
        for start, end, text in spans(body, config):
            hits = support_for(text, inherited, needs, config)
            if hits:
                options.append(Span(pos, start, end, header + "\n" + body[start:end],
                                    frozenset(slot for slot, _ in hits),
                                    max(score for _, score in hits) + 0.1 * float(candidates.relevance[pos])))

    confirmed = set().union(*(support for _, support in existing))
    if nested:
        witness = max(nested, key=lambda span: (span.score, span.start - span.end))
        focused = HEADING + witness.block
        count = len(encoding.encode(focused, disallowed_special=()))
        if count <= budget:
            report = diagnostics(confirmed, confirmed, needs, [], 0)
            report["compacted_span"] = span_origin(witness, candidates)
            return ([witness.position], focused, count), report
    attainable = confirmed.union(*(span.support for span in options))
    if confirmed == attainable or (paired and len(attainable) != len(needs)):
        return initial, diagnostics(confirmed, confirmed, needs, [], 0)
    coverage = dict(existing)
    active = dict(zip(selected, selected_blocks, strict=True))
    inserted, replaced = [], 0
    covered = confirmed.copy()
    while covered < attainable:
        available = [span for span in options if span.position not in active and span.support - covered]
        order = sorted(available, key=lambda span: (
            -len(span.support - covered), -span.score, span.end - span.start, span.position, span.start,
        ))
        acquired = False
        for span in order:
            # Prefer appending a short original span. If it would overflow, exchange
            # a passage only when every previously supported requirement is preserved.
            for drop in [None, *sorted(active, key=lambda pos: (-len(active[pos]), pos))]:
                kept = {pos: block for pos, block in active.items() if pos != drop}
                next_coverage = span.support.union(*(coverage[pos] for pos in kept))
                if not covered <= next_coverage:
                    continue
                kept[span.position] = span.block
                trial = HEADING + SEPARATOR.join(kept.values())
                count = len(encoding.encode(trial, disallowed_special=()))
                if count > budget:
                    continue
                active, context, tokens = kept, trial, count
                covered = next_coverage
                coverage[span.position] = span.support
                inserted.append(span_origin(span, candidates))
                replaced += drop is not None
                acquired = True
                break
            if acquired:
                break
        if not acquired:
            break
    if paired and len(covered) != len(needs):
        return initial, diagnostics(confirmed, confirmed, needs, [], 0)
    return (list(active), context, tokens), diagnostics(confirmed, covered, needs, inserted, replaced)


def span_origin(span, candidates):
    return {"chunk_id": candidates.ids[span.position], "start": span.start,
            "end": span.end, "requirements": sorted(span.support)}


def diagnostics(before, after, needs, inserted, replaced):
    return {"added": len(inserted) - replaced, "replaced": replaced,
            "unmet_before": len(needs) - len(before), "unmet_after": len(needs) - len(after),
            "fact_requirements": len(needs), "fact_covered_before": len(before), "fact_covered_after": len(after),
            "fact_spans": inserted}
