"""Same-weights CPU execution graph for short local context embeddings."""
from dataclasses import dataclass


@dataclass
class ContextEncoder:
    model: object
    compiled: object = None
    torch: object = None

    @property
    def backend(self):
        return "torchscript-float32-cpu" if self.compiled is not None else "sentence-transformers"

    def encode(self, texts):
        if self.compiled is not None:
            try:
                features = self.model.tokenize(texts)
                args = (features["input_ids"], features["attention_mask"],
                        features.get("token_type_ids", self.torch.zeros_like(features["input_ids"])))
                with self.torch.inference_mode():
                    return self.compiled(*args).numpy()
            except (RuntimeError, KeyError, TypeError):
                # Keep generic models and unexpected inputs on the established
                # encoder rather than making retrieval dependent on tracing.
                self.compiled = None
        return self.model.encode(texts, normalize_embeddings=True)


def prepare_context_encoder(model):
    result = ContextEncoder(model)
    if not hasattr(model, "tokenize") or not hasattr(model, "device") or model.device.type != "cpu":
        return result
    children = list(model.children())
    if [type(module).__name__ for module in children] != ["Transformer", "Pooling", "Normalize"]:
        return result
    if type(children[0].auto_model).__name__ != "BertModel":
        return result
    try:
        import numpy as np
        import torch
        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = children[0].auto_model
                self.tail = torch.nn.ModuleList(children[1:])

            def forward(self, input_ids, attention_mask, token_type_ids):
                features = {"input_ids": input_ids, "attention_mask": attention_mask,
                    "token_embeddings": self.transformer(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, return_dict=False)[0]}
                for module in self.tail:
                    features = module(features)
                return torch.nn.functional.normalize(features["sentence_embedding"], p=2, dim=1)
        sample = model.tokenize(["Short local context.", "A patient presents with persistent pain and fever. " * 4])
        args = (sample["input_ids"], sample["attention_mask"], sample.get("token_type_ids", torch.zeros_like(sample["input_ids"])))
        with torch.inference_mode():
            compiled = torch.jit.freeze(torch.jit.trace(Module().eval(), args, strict=False, check_trace=False))
        result.compiled, result.torch = compiled, torch
        # Verify different lengths, a mixed batch and truncation before using
        # this graph. No dtype change, quantization or alternate model weights.
        probes = ["A short clinical context.", "clinical history and examination " * 300, "A river bank after the flood."]
        for texts in [[probes[0]], [probes[1]], probes]:
            expected = model.encode(texts, normalize_embeddings=True)
            actual = result.encode(texts)
            if not np.array_equal(expected, actual):
                result.compiled = None
                break
    except (RuntimeError, ValueError, TypeError, AttributeError):
        result.compiled = None
    return result
