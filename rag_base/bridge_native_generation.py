"""Use Bridge's factual candidates as demonstrations for source-to-text tasks."""

from collections import Counter
import math
import re

from sklearn.feature_extraction.text import TfidfVectorizer


VERSION = "bridge-native-generation-v1"
EXAMPLE_COUNT = 3
EVIDENCE_TOKENS = 950
CANDIDATE_COUNT = 32
BRIDGE_CANDIDATES = 12

INSTRUCTIONS = {
    "aeslc": (
        "Write the email subject a sender would actually use. Capture the main topic or request in a "
        "short subject line, usually 2 to 7 words. Prefer the email's exact wording for the key topic, "
        "project, organization, document title or identifier. Include the sender's specific action "
        "when it distinguishes the message. An explicit, directly relevant subject or forwarded title "
        "in the email is a useful clue. Skip greetings, signatures and incidental detail."
    ),
    "dart": (
        "Turn every input triple into clear, natural English. Express each relation with a fluent verb "
        "or phrase rather than copying its field label. Keep the direction of the relation and preserve "
        "the names, values, dates, units and negation in the input. Combine related facts where natural. "
        "Use one or more short sentences without headings or lists."
    ),
}


def predicate_key(label):
    label = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", label)
    return " ".join(re.findall(r"[^\W_]+", label.casefold()))


class BridgeDemonstrations:
    """Rerank Bridge and dense candidates using the source task's structure."""

    def __init__(self, task, corpus, train, encoder):
        self.task = task
        self.corpus = corpus
        self.train = train
        self.encoding = encoder
        if len(train) != len(corpus.chunks):
            raise ValueError("Training examples do not align with the raw vector index")
        for i, row in enumerate(train):
            raw = f"Training input:\n{row['input']}\nTraining reference:\n{row['answer']}"
            if corpus.chunks[i].strip() != raw.strip():
                raise ValueError(f"Training input and index disagree at chunk {i}")
        if task == "dart":
            self.predicates = [{predicate_key(t[1]) for t in row["triples"]} for row in train]
            self.predicate_counts = Counter(key for sample in self.predicates for key in sample)
        else:
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
            self.inputs = self.tfidf.fit_transform(row["input"] for row in train)

    def _dart_scores(self, triples, ids):
        target = {predicate_key(t[1]) for t in triples}
        weights = {p: 1.0 + math.log((1 + len(self.train)) / (1 + self.predicate_counts[p])) for p in target}
        total = sum(weights.values()) or 1.0
        for cid in ids:
            found = self.predicates[cid]
            coverage = sum(weights[p] for p in target & found) / total
            precision = len(target & found) / max(1, len(found))
            yield coverage * (0.8 + 0.2 * precision)

    def choose(self, item, vector, bridge_evidence):
        dense = dict(self.corpus.dense_ids(vector, "", k=CANDIDATE_COUNT))
        bridge = {int(s["chunk_id"]): float(s["similarity"]) for s in bridge_evidence.sources}
        ids = sorted(dense.keys() | bridge.keys())
        if self.task == "dart":
            match = self._dart_scores(item["triples"], ids)
            match_weight = 0.72
        else:
            query = self.tfidf.transform([item["input"]])
            match = (self.inputs[ids] @ query.T).toarray().ravel()
            match_weight = 0.36
        scores = {
            cid: match_weight * float(alignment) + (1 - match_weight) * max(-1.0, dense.get(cid, bridge.get(cid, -1.0)))
            + (0.06 if cid in bridge else 0.0)
            for cid, alignment in zip(ids, match, strict=True)
        }
        ranked = sorted(ids, key=lambda cid: (-scores[cid], cid))
        diagnostics = {"dense_candidates": list(dense), "bridge_candidates": list(bridge),
                       "candidate_count": len(ids)}
        return ranked, diagnostics

    def prompt(self, item, ranked):
        heading = "TRAINING DEMONSTRATIONS\nThese separate examples illustrate output style and phrasing."
        example_text = ""
        used = 0
        selected = []
        seen = set()
        for cid in ranked:
            row = self.train[cid]
            if row["input_sha256"] == item["input_sha256"] or row["input_sha256"] in seen:
                continue
            source = row["input"]
            if self.task == "aeslc":
                body = self.encoding.encode(source, disallowed_special=())
                source = self.encoding.decode(body[:200])
            block = f"[Example {len(selected) + 1}]\nInput:\n{source}\nOutput:\n{row['answer']}"
            candidate = f"{example_text}\n\n{block}" if example_text else block
            size = len(self.encoding.encode(candidate, disallowed_special=()))
            if size > EVIDENCE_TOKENS:
                continue
            example_text = candidate
            selected.append(cid)
            seen.add(row["input_sha256"])
            used = size
            if len(selected) == EXAMPLE_COUNT:
                break
        prompt = (
            INSTRUCTIONS[self.task] + " The facts for your output come exclusively from TARGET INPUT. "
            "Training examples are independent.\n\n"
            + heading + "\n\n" + example_text + "\n\n"
            + "TARGET INPUT\n" + item["input"]
            + "\n\nReturn the final output on a single line starting with **Answer:**."
        )
        return prompt, selected, used, example_text
