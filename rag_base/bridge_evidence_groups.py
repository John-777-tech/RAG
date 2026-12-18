"""Select coherent source passages or complete demonstrations from one Bridge pool."""

from pathlib import Path

import numpy as np

from rag_base.bridge_coverage import CoverageBridge, HEADING, terms
from rag_base.bridge_long_document import LongDocumentBridge
from rag_base.bridge_native_generation import INSTRUCTIONS, predicate_key


def render_answer(task, context, query):
    """Keep task instructions independent of passage retrieval and test references."""
    if task in INSTRUCTIONS:
        instruction = INSTRUCTIONS[task] + (
            " Retrieved examples illustrate how to express the result. Use only facts from the target. "
            "Return exactly one line beginning with **Answer:** followed by the requested output alone."
        )
        return instruction + "\n\n" + context + "\n\n[Target]\n" + query
    evidence = context.removeprefix(HEADING)
    return LongDocumentBridge.prompt(query, evidence, direct=True)


def predicates(text):
    lines = [line.split(" | ") for line in text.strip().splitlines() if line.strip()]
    if lines and all(len(line) == 3 for line in lines):
        return {predicate_key(line[1]) for line in lines}
    return set()


def input_part(chunk):
    start, separator, rest = chunk.partition("Training input:\n")
    text, boundary, _ = rest.rpartition("\nTraining reference:\n")
    if start or not separator or not boundary:
        raise ValueError("Expected one complete training input and reference")
    return text


class CoherentBridge(CoverageBridge):
    def select_context(self, query, encoded, pool, *, examples=False):
        """Rank by relevance and marginal support. Pack in-scope neighbours in reading order."""
        ids = pool.ids
        bodies = [self.corpus.chunks[cid] for cid in ids]
        files = [self.corpus.metadata[cid]["source_file"] for cid in ids]
        positions = {cid: i for i, cid in enumerate(ids)}
        whole = np.einsum("ij,j->i", pool.vectors, encoded[0])
        relevance = 0.5 * whole + 0.5 * pool.relevance
        query_terms = terms(query)
        if examples:
            inputs = [input_part(body) for body in bodies]
            keys = predicates(query)
            features = [predicates(text) if keys else terms(text) for text in inputs]
            target = keys or query_terms
            # Input-side matching prevents words in example answers from dominating example selection.
            match = [len(target & doc) / max(1, len(target | doc)) for doc in features]
            relevance = 0.4 * relevance + 0.6 * np.asarray(match)
        else:
            for i, file in enumerate(files):
                title = terms(Path(file).stem)
                relevance[i] += 0.08 * len(title & query_terms) / max(1, len(title))

        limit = self.config.max_context_tokens
        available = np.ones(len(ids), dtype=bool)
        covered = np.zeros(pool.support.shape[1])
        redundant = np.zeros(len(ids))
        selected, accepted, seen = [], [], set()
        tokens, context = 0, HEADING.rstrip()
        max_groups = 3 if examples else 18
        group_count = 0
        while available.any() and group_count < max_groups:
            gain = np.maximum(pool.support - covered, 0).mean(axis=1)
            utility = relevance + 0.20 * gain - 0.15 * redundant
            anchor = int(np.argmax(np.where(available, utility, -np.inf)))
            available[anchor] = False
            if bodies[anchor] in seen:
                continue
            group = [anchor]
            if not examples:
                for delta in (-1, 1):
                    near = positions.get(ids[anchor] + delta)
                    if near is not None and available[near] and files[near] == files[anchor]:
                        if bodies[near] not in seen and bodies[near] not in (bodies[j] for j in group):
                            group.append(near)
            # Never lose a high-ranked anchor because its full neighbourhood did not fit.
            for attempt in (sorted(group), [anchor]) if len(group) > 1 else ([anchor],):
                block = "\n\n".join(
                    f"[Chunk C{ids[j]} | {Path(files[j]).name}]\n{bodies[j]}" for j in attempt)
                proposed = HEADING + "\n\n---\n\n".join([*accepted, block])
                size = len(self.encoding.encode(proposed, disallowed_special=()))
                if size <= limit:
                    break
            else:
                continue
            accepted.append(block)
            selected.extend(attempt)
            seen.update(bodies[j] for j in attempt)
            available[attempt] = False
            covered = np.maximum(covered, pool.support[attempt].max(axis=0))
            similarities = np.einsum("ij,kj->ik", pool.vectors, pool.vectors[attempt])
            redundant = np.maximum(redundant, similarities.max(axis=1))
            group_count += 1
            tokens, context = size, proposed
        if not selected:
            raise ValueError("No intact evidence block fits the configured budget")
        return context, tokens, [ids[j] for j in selected]

    def retrieve(self, query, enc, scope, source_files=None, *, examples=False, candidate_ids=None):
        pool = self.score_candidates(query, enc, scope, source_files)
        replayed = candidate_ids is not None and pool.ids != candidate_ids
        if replayed:
            pool = self.score_candidate_ids(enc, candidate_ids, pool.bridge_ids.intersection(candidate_ids),
                                            pool.bridge_fallback)
        context, tokens, ids = self.select_context(query, enc, pool, examples=examples)
        return context, tokens, ids, {"candidate_ids": pool.ids, "candidate_replayed": replayed}
