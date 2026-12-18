"""Budget source inputs without dropping text or changing original Chunk IDs."""
from __future__ import annotations


def source_windows(text, encoding, max_tokens=3000, overlap_chars=160):
    if max_tokens < 1 or overlap_chars < 0:
        raise ValueError("Invalid source window budget")
    if len(encoding.encode(text, disallowed_special=())) <= max_tokens:
        return [(0, len(text), text)]
    windows, start = [], 0
    while start < len(text):
        # Search a bounded character interval; keep exact original Unicode text.
        low, high = start + 1, min(len(text), start + max_tokens * 6)
        while low < high:
            middle = (low + high + 1) // 2
            if len(encoding.encode(text[start:middle], disallowed_special=())) <= max_tokens:
                low = middle
            else:
                high = middle - 1
        end = low
        if len(encoding.encode(text[start:end], disallowed_special=())) > max_tokens:
            raise ValueError("A source character exceeds the token budget")
        windows.append((start, end, text[start:end]))
        if end == len(text):
            break
        start = end - min(overlap_chars, max(0, (end - start) // 4))
    return windows


def relation_source_groups(corpus, encoding, size=10, token_budget=6000):
    groups = []
    for ids in corpus.files.values():
        pending, tokens = [], 0
        for cid in ids:
            for start, end, text in source_windows(corpus.chunks[cid], encoding):
                count = len(encoding.encode(text, disallowed_special=()))
                if pending and (len(pending) >= size or tokens + count > token_budget):
                    groups.append(pending)
                    pending, tokens = [], 0
                pending.append((cid, start, end, text))
                tokens += count
        if pending:
            groups.append(pending)
    return groups
