"""bge-small-en-v1.5 on ONNX Runtime (CPU): no PyTorch needed."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from rag_ladder.data import DATA_DIR, download

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MAX_TOKENS = 512
# The model card asks for this prefix on queries only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        base = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
        folder = DATA_DIR / "bge-small-en-v1.5"
        tokenizer = download(f"{base}/tokenizer.json", folder / "tokenizer.json")
        model = download(f"{base}/onnx/model.onnx", folder / "model.onnx")
        self._tokenizer = Tokenizer.from_file(str(tokenizer))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def embed(self, texts: list[str], batch: int = 32) -> np.ndarray:
        """Unit vectors, one row per text."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding per batch
        out: list[np.ndarray | None] = [None] * len(texts)
        for start in range(0, len(order), batch):
            ids = order[start : start + batch]
            enc = self._tokenizer.encode_batch([texts[i] for i in ids])
            inputs = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
            }
            cls = self._session.run(None, inputs)[0][:, 0]  # bge uses the [CLS] vector
            for i, v in zip(ids, cls / np.linalg.norm(cls, axis=1, keepdims=True), strict=True):
                out[i] = v
        return np.array(out, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([QUERY_PREFIX + query])[0]

    def embed_cached(self, texts: list[str], folder: Path = DATA_DIR) -> np.ndarray:
        """Vectors of the corpus are stored on disk; new texts or a new model give a new file."""
        key = hashlib.sha256("\0".join([MODEL, REVISION, *texts]).encode()).hexdigest()[:12]
        path = folder / f"embeddings-{key}.npy"
        if not path.exists():
            np.save(path, self.embed(texts))
        return np.load(path)
