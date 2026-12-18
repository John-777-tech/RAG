"""Encode long queries without losing tokens past the first model window."""

import numpy as np


def encode_retrieval_query(model, query, *, normalize_embeddings=True):
    """Use the existing encoder for short queries and pool full windows for long ones."""
    tokenizer = getattr(model, "tokenizer", None)
    window = getattr(model, "max_seq_length", None)
    if tokenizer is None or not getattr(tokenizer, "is_fast", False) or not window:
        return model.encode([query], normalize_embeddings=normalize_embeddings)[0]
    windows = tokenizer(
        query.strip(), max_length=window, truncation=True, return_overflowing_tokens=True,
        return_special_tokens_mask=True, padding=True, return_tensors="pt",
    )
    if len(windows["input_ids"]) == 1:
        return model.encode([query], normalize_embeddings=normalize_embeddings)[0]

    import torch

    weights = (windows["attention_mask"] * (1 - windows["special_tokens_mask"])).sum(dim=1)
    features = {name: windows[name].to(model.device) for name in tokenizer.model_input_names if name in windows}
    model.eval()
    with torch.inference_mode():
        vectors = model(features)["sentence_embedding"].cpu().numpy()
    pooled = np.average(vectors, axis=0, weights=weights.numpy()).astype(vectors.dtype)
    norm = np.linalg.norm(pooled)
    return pooled / norm if normalize_embeddings and norm else pooled
