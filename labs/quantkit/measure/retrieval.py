"""Search over a stored index of embeddings: read an index file, rank the documents, score Recall@5."""

from pathlib import Path

import numpy as np

from quantkit.pins import KitError

K = 5


class Index:
    """An index file: `vectors` (floats), or `codes` with a `scale` and optionally a `zero_point`.

    `matrix` is what a search uses: the vectors, or (codes - zero point) x scale, computed from the codes
    exactly as they are stored (an unsigned code of 248 is 248, whatever the writer meant).
    """

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise KitError(f"file not found: {path}")
        with np.load(self.path) as data:
            self.arrays = {name: data[name] for name in data.files}
        if "vectors" in self.arrays:
            self.matrix = np.asarray(self.arrays["vectors"], dtype=np.float32)
            self.storage = "fp32" if self.arrays["vectors"].dtype == np.float32 else str(self.arrays["vectors"].dtype)
        elif "codes" in self.arrays and "scale" in self.arrays:
            codes = self.arrays["codes"]
            zero_point = np.asarray(self.arrays.get("zero_point", 0)).astype(np.float32)
            self.matrix = ((codes.astype(np.float32) - zero_point) * np.float32(self.arrays["scale"])).astype(np.float32)
            self.storage = f"int{codes.dtype.itemsize * 8}"
        else:
            raise KitError(f"{self.path.name} holds {', '.join(sorted(self.arrays)) or 'nothing'}; "
                           "an index file needs `vectors`, or `codes` and `scale`")
        if self.matrix.ndim != 2:
            raise KitError(f"{self.path.name}: the stored vectors must be a table of rows, one per document")
        ids = self.arrays.get("ids")
        self.ids = None if ids is None else [str(i) for i in ids]

    @property
    def index_bytes(self):
        """Stored bytes: every array except `ids`; a zero point that is all zeros is not counted."""
        total = 0
        for name, array in self.arrays.items():
            if name == "ids" or (name == "zero_point" and not np.any(array)):
                continue
            total += int(array.nbytes)
        return total

    def doc_ids(self, docs):
        """The document id of each row: the file's `ids`, or the order of docs.jsonl when it has none."""
        known = [d["id"] for d in docs]
        ids = self.ids if self.ids is not None else known
        if len(ids) != len(self.matrix):
            raise KitError(f"{self.path.name} has {len(self.matrix)} rows but the ids list has {len(ids)}")
        if len(self.matrix) != len(known) or set(ids) != set(known):
            raise KitError(f"{self.path.name} has {len(self.matrix)} rows; the corpus has {len(known)} documents: "
                           "encode the same documents the queries are judged against")
        return ids


def rank(scores):
    """Document positions, best first. A tie keeps the stored order."""
    return np.argsort(-np.asarray(scores), kind="stable")


def top_k(scores, ids, k=K):
    return [ids[j] for j in rank(scores)[:k]]


def recall_at_k(tops, queries):
    """Mean over queries of (relevant entries found in the top list) / (relevant entries)."""
    values = [len(set(q["relevant"]) & set(top)) / len(q["relevant"]) for top, q in zip(tops, queries)]
    return float(np.mean(values))


def search(index, ids, query_vectors):
    """The top-5 id list of each query: exact search, dot product against every stored row."""
    scores = query_vectors @ index.matrix.T
    return [top_k(row, ids) for row in scores], scores
