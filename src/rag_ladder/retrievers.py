"""Retrievers share one method: search(query, k) -> chunks, best first."""

from __future__ import annotations

import re
from typing import Protocol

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
