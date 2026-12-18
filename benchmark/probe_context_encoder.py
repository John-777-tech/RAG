"""Local same-weights TorchScript encoder probe; no answer API calls."""
import os
import sys
import time
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work/same_api_100/deps"))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def main():
    import torch
    import numpy as np
    from rag_base.embed_model import get_embed_model
    from rag_base.entity_context import local_contexts
    from rag_base.bridge_enhancements import embedding_to_lsh_signature
    torch.set_num_threads(1)
    sys.addaudithook(lambda event, args: (_ for _ in ()).throw(RuntimeError("No network")) if event == "socket.connect" else None)
    model = get_embed_model()
    print([(name, type(module).__name__) for name, module in model.named_children()], flush=True)
    class ContextModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = model[0].auto_model
            self.tail = torch.nn.ModuleList(list(model.children())[1:])
        def forward(self, input_ids, attention_mask, token_type_ids):
            features = {"input_ids": input_ids, "attention_mask": attention_mask,
                        "token_embeddings": self.transformer(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids, return_dict=False)[0]}
            for module in self.tail:
                features = module(features)
            return torch.nn.functional.normalize(features["sentence_embedding"], p=2, dim=1)
    module = ContextModule().eval()
    sample = model.tokenize(["Short local context.", "A patient presents with persistent pain and fever. " * 4])
    args = (sample["input_ids"], sample["attention_mask"], sample.get("token_type_ids", torch.zeros_like(sample["input_ids"])))
    with torch.inference_mode():
        compiled = torch.jit.freeze(torch.jit.trace(module, args, strict=False, check_trace=False))
    def encode(texts):
        features = model.tokenize(texts)
        args = (features["input_ids"], features["attention_mask"], features.get("token_type_ids", torch.zeros_like(features["input_ids"])))
        with torch.inference_mode():
            return compiled(*args).numpy()
    questions = json.loads((ROOT / "work/same_api_100/full_medqa_100_manifest.json").read_text())
    rows = json.loads((PROJECT / "outputs/bridge-fast-query/medqa_rows.json").read_text())
    texts = list(dict.fromkeys(window["text"] for item, row in zip(questions, rows)
        for entity in row["before"]["diagnostics"]["entities"]
        for window in local_contexts(item.get("prompt", item.get("question")), entity, max_chars=320)))
    ref, candidate = [], []
    for text in texts:
        ref.append(model.encode([text], normalize_embeddings=True)[0])
        candidate.append(encode([text])[0])
    equal = sum(embedding_to_lsh_signature(a) == embedding_to_lsh_signature(b) for a, b in zip(ref, candidate))
    print("Signatures", equal, "/", len(texts), "max abs diff", float(np.max(np.abs(np.asarray(ref) - np.asarray(candidate)))), flush=True)
    timing = {}
    for name, function in [("reference", lambda t: model.encode(t, normalize_embeddings=True)), ("torchscript", encode)]:
        for text in texts[:3]:
            function([text])
        start = time.perf_counter()
        for text in texts[:100]:
            function([text])
        timing[name] = (time.perf_counter() - start) / min(100, len(texts))
    print(json.dumps(timing), flush=True)


PROJECT = ROOT.parents[2]
if __name__ == "__main__":
    main()
