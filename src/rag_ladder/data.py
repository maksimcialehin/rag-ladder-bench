"""MultiHop-RAG: 609 news articles and 2556 questions with gold answers and evidence."""

from __future__ import annotations

import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DATASET = "yixuantt/MultiHopRAG"
REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
DATA_DIR = Path("data")
CHUNK_WORDS = 200
# Questions per type; the splits never overlap. Prompts are tuned on dev, retrievers are compared
# on search (no LLM, so it can be larger), final numbers come from test.
SPLITS = {"dev": (0, 10), "test": (10, 60), "search": (60, 160)}


@dataclass(frozen=True, slots=True)
class Article:
    title: str
    source: str
    date: str
    body: str


@dataclass(frozen=True, slots=True)
class Chunk:
    article: Article
    text: str

    def render(self) -> str:
        a = self.article
        return f"[{a.title} | {a.source} | {a.date}]\n{self.text}"


@dataclass(frozen=True, slots=True)
class Question:
    id: int  # position in the dataset file
    text: str
    answer: str
    type: str  # inference | comparison | temporal | null
    evidence: tuple[tuple[str, str], ...]  # (article title, fact)


def download(url: str, path: Path) -> Path:
    """Fetch once; a broken download never leaves a half-written file under the final name."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def _load(name: str) -> list[dict]:
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
    path = download(url, DATA_DIR / name)
    return json.loads(path.read_text(encoding="utf-8"))


def load_articles() -> list[Article]:
    return [
        Article(r["title"], r["source"], r["published_at"][:10], r["body"])
        for r in _load("corpus.json")
    ]


def load_questions() -> list[Question]:
    return [
        Question(
            id=i,
            text=r["query"],
            answer=r["answer"],
            type=r["question_type"].removesuffix("_query"),
            evidence=tuple((e["title"], e["fact"]) for e in r["evidence_list"]),
        )
        for i, r in enumerate(_load("MultiHopRAG.json"))
    ]


def select(questions: list[Question], split: str) -> list[Question]:
    """The same number of questions of each type, in a fixed random order."""
    by_type: defaultdict[str, list[Question]] = defaultdict(list)
    for q in questions:
        by_type[q.type].append(q)
    start, end = SPLITS[split]
    out = []
    for t in sorted(by_type):
        random.Random(f"rag-ladder-{t}").shuffle(by_type[t])
        out += by_type[t][start:end]
    return out


def chunk_article(article: Article, max_words: int = CHUNK_WORDS) -> list[Chunk]:
    """Whole paragraphs packed up to max_words; longer paragraphs are cut."""
    chunks: list[Chunk] = []
    current: list[str] = []
    size = 0
    for paragraph in article.body.split("\n"):
        words = paragraph.split()
        for i in range(0, len(words), max_words):
            piece = words[i : i + max_words]
            if current and size + len(piece) > max_words:
                chunks.append(Chunk(article, "\n".join(current)))
                current, size = [], 0
            current.append(" ".join(piece))
            size += len(piece)
    if current:
        chunks.append(Chunk(article, "\n".join(current)))
    return chunks
