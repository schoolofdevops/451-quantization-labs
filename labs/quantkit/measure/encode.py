"""Sentence embeddings from an ONNX encoder: tokenize, run, average over the real tokens, normalize."""

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from quantkit.pins import KitError

BATCH = 32


def load_tokenizer(path):
    """The tokenizer file pads every input to a fixed length; turn that off, so each batch is padded to its longest item."""
    path = Path(path)
    if not path.is_file():
        raise KitError(f"tokenizer not found: {path}; run the module's setup.sh to download it")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.padding = None
    return tokenizer.compile()


class Encoder:
    """One ONNX encoder and its tokenizer. `embed` returns float32 [n, dim] vectors of length 1."""

    def __init__(self, model, tokenizer, threads=1, provider="CPUExecutionProvider"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(str(model), options, providers=[provider])
        except Exception as e:
            raise KitError(f"{Path(model).name} could not be loaded: {e}")
        self.names = [i.name for i in self.session.get_inputs()]
        if "input_ids" not in self.names:
            raise KitError(f"{Path(model).name} has no input named input_ids "
                           f"(its inputs: {', '.join(self.names)}); it is not a text encoder")
        self.tokenizer = tokenizer
        self.model_name = Path(model).name

    def embed(self, texts):
        """Masked mean of the first output over each text's own tokens, divided by its L2 norm."""
        lists = [self.tokenizer.encode(t).ids for t in texts]
        longest = max(len(ids) for ids in lists)
        ids = np.zeros((len(lists), longest), dtype=np.int64)
        mask = np.zeros_like(ids)
        for row, item in enumerate(lists):
            ids[row, :len(item)] = item
            mask[row, :len(item)] = 1
        feed = {"input_ids": ids}
        if "attention_mask" in self.names:
            feed["attention_mask"] = mask
        if "token_type_ids" in self.names:
            feed["token_type_ids"] = np.zeros_like(ids)
        try:
            out = self.session.run(None, feed)[0]
        except Exception as e:
            raise KitError(f"{self.model_name} could not be run: {e}")
        if out.ndim != 3:
            raise KitError(f"{self.model_name}: expected one vector per token, got an output with {out.ndim} dimensions")
        keep = mask[..., None].astype(np.float32)
        mean = (out * keep).sum(axis=1) / np.maximum(keep.sum(axis=1), 1e-9)
        norm = np.linalg.norm(mean, axis=1, keepdims=True)
        return (mean / np.maximum(norm, 1e-12)).astype(np.float32)

    def embed_documents(self, texts, batch=BATCH):
        """(vectors, ms per document): the time of each batch, tokenizing included, divided by its size."""
        vectors, times = [], []
        for start in range(0, len(texts), batch):
            chunk = texts[start:start + batch]
            began = time.perf_counter()
            vectors.append(self.embed(chunk))
            elapsed = (time.perf_counter() - began) * 1e3
            times += [elapsed / len(chunk)] * len(chunk)
        return np.concatenate(vectors), times

    def embed_queries(self, texts, warmup=20):
        """(vectors, ms per query): each query alone, tokenizing included, after `warmup` discarded runs."""
        for i in range(warmup):
            self.embed([texts[i % len(texts)]])
        vectors, times = [], []
        for text in texts:
            began = time.perf_counter()
            vectors.append(self.embed([text]))
            times.append((time.perf_counter() - began) * 1e3)
        return np.concatenate(vectors), times
