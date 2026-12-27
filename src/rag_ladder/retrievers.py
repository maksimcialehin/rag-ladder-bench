"""Retrievers share one method: search(query, k) -> chunks, best first."""

from __future__ import annotations

import re
from typing import Any, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from rag_ladder.data import Chunk


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Chunk]: ...


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        # render() adds title, source and date: questions often name them.
        self._index = BM25Okapi([tokenize(c.render()) for c in chunks])

    def search(self, query: str, k: int) -> list[Chunk]:
        scores = self._index.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [self.chunks[i] for i in order if scores[i] > 0]


class Dense:
    """Cosine similarity of embeddings; exact search, 6.5k vectors need no vector database."""

    def __init__(self, chunks: list[Chunk], embedder: Any) -> None:
        self.chunks, self.embedder = chunks, embedder
        self._vectors = embedder.embed_cached([c.render() for c in chunks])

    def search(self, query: str, k: int) -> list[Chunk]:
        scores = self._vectors @ self.embedder.embed_query(query)
        return [self.chunks[i] for i in np.argsort(-scores, kind="stable")[:k]]


class Hybrid:
    """Reciprocal rank fusion: ranks are comparable between retrievers, scores are not."""

    def __init__(self, *retrievers: Retriever, depth: int = 50, c: int = 60) -> None:
        self.retrievers, self.depth, self.c = retrievers, depth, c

    def search(self, query: str, k: int) -> list[Chunk]:
        scores: dict[Chunk, float] = {}
        for retriever in self.retrievers:
            for rank, chunk in enumerate(retriever.search(query, self.depth), 1):
                scores[chunk] = scores.get(chunk, 0.0) + 1 / (self.c + rank)
        return sorted(scores, key=lambda chunk: -scores[chunk])[:k]
