"""One shared Transformer pass for global and entity-local representations."""
from dataclasses import dataclass, field
import hashlib
import json

import numpy as np

from rag_base.bridge_enhancements import embedding_to_lsh_signature
from rag_base.entity_context import local_contexts

TOKEN_CONTEXT_POLICY = "entity-shared-token-pool-v1"
TOKEN_QUERY_VERSION = "bridge-shared-token-v1"
ROUTING = {"enabled": True, "max_entities": 8, "max_tokens": 192,
           "min_similarity": .50, "min_margin": .025, "min_support_ratio": .50}


@dataclass
class EncodedText:
    text: str
    global_vector: object
    offsets: np.ndarray
    token_vectors: np.ndarray
    segments: int
    forward_calls: int
    policy: str = TOKEN_CONTEXT_POLICY
    signature_cache: dict = field(default_factory=dict)
    total_tokens: int = 0
    recognized_entities: object = None

    def signature(self, start, end, bits=32):
        key = (int(start), int(end), int(bits))
        if key not in self.signature_cache:
            selected = (self.offsets[:, 0] < end) & (self.offsets[:, 1] > start)
            if not np.any(selected):
                raise RuntimeError(f"No encoded tokens cover context {start}:{end}")
            vector = self.token_vectors[selected].mean(axis=0, dtype=np.float32)
            norm = float(np.linalg.norm(vector))
            if norm:
                vector = vector / norm
            self.signature_cache[key] = embedding_to_lsh_signature(vector, bits=bits)
        return self.signature_cache[key]

    def entity_signatures(self, entity, max_chars=320, bits=32):
        return [self.signature(span["start"], span["end"], bits) for span in local_contexts(self.text, entity, max_chars=max_chars)]


def assemble_text(text, pieces, global_vector, forward_calls):
    """Deduplicate overflow tokens, choosing the most central representation."""
    chosen = {}
    for piece_number, offsets, vectors in pieces:
        real = [(i, int(start), int(end)) for i, (start, end) in enumerate(offsets) if end > start]
        for j, (i, start, end) in enumerate(real):
            centrality = min(j, len(real) - j - 1)
            previous = chosen.get((start, end))
            if previous is None or (centrality, -piece_number) > previous[0]:
                chosen[start, end] = ((centrality, -piece_number), vectors[i])
    keys = sorted(chosen)
    offsets = np.asarray(keys, dtype=np.int64).reshape(-1, 2)
    dimension = pieces[0][2].shape[-1] if pieces else 0
    vectors = np.stack([chosen[key][1] for key in keys]) if keys else np.empty((0, dimension), dtype=np.float32)
    return EncodedText(text, global_vector, offsets, vectors, len(pieces), forward_calls)


class SharedTokenEncoder:
    def __init__(self, model, *, max_tokens=256, stride=64, batch_size=32, trace=True):
        import torch
        self.model, self.torch = model, torch
        self.tokenizer = model[0].tokenizer
        if not self.tokenizer.is_fast:
            raise RuntimeError("Shared token contexts require a fast tokenizer with character offsets")
        self.max_tokens = min(max_tokens, int(model.max_seq_length))
        self.stride, self.batch_size = stride, batch_size
        self.compiled = None
        self.backend = "torch-eager-float32-cpu"
        if model.device.type != "cpu":
            raise ValueError("This experiment uses CPU float32 consistently")
        if trace:
            self._prepare_graph()

    def _reference(self, features):
        result = self.model(features)
        return self.torch.nn.functional.normalize(result["sentence_embedding"], p=2, dim=1), result["token_embeddings"]

    def _prepare_graph(self):
        torch, model = self.torch, self.model
        children = list(model.children())
        if [type(module).__name__ for module in children] != ["Transformer", "Pooling", "Normalize"]:
            return
        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = children[0].auto_model
                self.tail = torch.nn.ModuleList(children[1:])
            def forward(self, input_ids, attention_mask, token_type_ids):
                tokens = self.transformer(input_ids=input_ids, attention_mask=attention_mask,
                    token_type_ids=token_type_ids, return_dict=False)[0]
                features = {"input_ids": input_ids, "attention_mask": attention_mask, "token_embeddings": tokens}
                for module in self.tail:
                    features = module(features)
                return torch.nn.functional.normalize(features["sentence_embedding"], p=2, dim=1), tokens
        sample = model.tokenize(["Short context.", "Clinical history and examination. " * 5])
        args = (sample["input_ids"], sample["attention_mask"], sample.get("token_type_ids", torch.zeros_like(sample["input_ids"])))
        with torch.inference_mode():
            compiled = torch.jit.freeze(torch.jit.trace(Module().eval(), args, strict=False, check_trace=False))
            for texts in [["short"], ["extended clinical history " * 300], ["a symptom", "another symptom " * 50]]:
                features = model.tokenize(texts)
                expected = self._reference(dict(features))
                actual = compiled(features["input_ids"], features["attention_mask"], features.get("token_type_ids", torch.zeros_like(features["input_ids"])))
                if not all(torch.equal(left, right) for left, right in zip(expected, actual)):
                    return
        self.compiled, self.backend = compiled, "torchscript-float32-cpu"

    def identity(self):
        digest = hashlib.sha256()
        for name, tensor in self.model.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        vocab = hashlib.sha256(json.dumps(self.tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest()
        return {"policy": TOKEN_CONTEXT_POLICY, "weights_sha256": digest.hexdigest(), "tokenizer_sha256": vocab,
                "max_tokens": self.max_tokens, "stride": self.stride, "local_chars": 320, "signature_bits": 32,
                "forward_batch_size": self.batch_size,
                "pooling": "float32-mean-L2; overlapping tokens use most-central segment; special tokens excluded", "dtype": "float32"}

    def encode(self, texts, required_ranges=None, *, include_first=False):
        """Encode all query tokens, or just source segments covering saved spans."""
        torch = self.torch
        encoded = self.tokenizer(texts, padding=False, truncation=True, max_length=self.max_tokens,
            stride=self.stride, return_offsets_mapping=True, return_overflowing_tokens=True)
        mappings = encoded["overflow_to_sample_mapping"]
        selected = []
        token_counts = [0 for _ in texts]
        special = self.tokenizer.num_special_tokens_to_add(pair=False)
        for piece, unit in enumerate(mappings):
            first = piece == 0 or mappings[piece-1] != unit
            token_counts[unit] += max(0,len(encoded['input_ids'][piece])-special-(0 if first else self.stride))
            offsets = encoded["offset_mapping"][piece]
            real = [(start, end) for start, end in offsets if end > start]
            if required_ranges is not None:
                ranges = required_ranges[unit]
                if not (include_first and first) and (not real or not any(real[0][0] < end and real[-1][1] > start for start, end in ranges)):
                    continue
            selected.append(piece)
        selected.sort(key=lambda piece: -len(encoded["input_ids"][piece]))
        pieces, globals_, calls = [[] for _ in texts], [None for _ in texts], [0 for _ in texts]
        for begin in range(0, len(selected), self.batch_size):
            batch = selected[begin:begin + self.batch_size]
            features = [{key: encoded[key][piece] for key in ("input_ids", "attention_mask", "token_type_ids") if key in encoded} for piece in batch]
            padded = self.tokenizer.pad(features, padding=True, return_tensors="pt")
            with torch.inference_mode():
                if self.compiled is None:
                    vectors, tokens = self._reference(dict(padded))
                else:
                    vectors, tokens = self.compiled(padded["input_ids"], padded["attention_mask"], padded.get("token_type_ids", torch.zeros_like(padded["input_ids"])))
            units_in_batch = set()
            for row, piece in enumerate(batch):
                unit = mappings[piece]
                count = len(encoded["input_ids"][piece])
                pieces[unit].append((piece, encoded["offset_mapping"][piece], tokens[row, :count].numpy().copy()))
                if piece == 0 or mappings[piece - 1] != unit:
                    globals_[unit] = vectors[row].numpy().copy()
                units_in_batch.add(unit)
            for unit in units_in_batch:
                calls[unit] += 1
        result = [assemble_text(text, unit_pieces, vector, count) for text, unit_pieces, vector, count in zip(texts, pieces, globals_, calls)]
        for bundle,count in zip(result,token_counts):
            bundle.total_tokens=count
        return result

    def encode_query(self, query, entities=None):
        ranges = None if entities is None else [sorted({(span['start'],span['end']) for entity in entities for span in local_contexts(query,entity,max_chars=320)})]
        bundle = self.encode([query],required_ranges=ranges,include_first=True)[0]
        bundle.recognized_entities = None if entities is None else tuple(entities)
        if bundle.global_vector is None:
            raise RuntimeError("Query encoding did not include its first segment")
        return bundle
