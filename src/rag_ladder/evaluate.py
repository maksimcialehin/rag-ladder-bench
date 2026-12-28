"""Runs systems on a split, scores the answers without an LLM judge, prints tables."""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics as st
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rag_ladder.data import (
    DATASET,
    REVISION,
    SPLITS,
    Question,
    chunk_article,
    load_articles,
    load_questions,
    select,
)
from rag_ladder.embedder import Embedder
from rag_ladder.llm import LLM
from rag_ladder.retrievers import BM25, Dense, Hybrid, Retriever
from rag_ladder.systems import RAG, Agent, ClosedBook, Result

SYSTEMS = (
    "closed_book",
    "bm25",
    "bm25_k20",
    "dense",
    "hybrid",
    "agent",
    "agent_persistent",
    "agent_hybrid",
)
Row = dict[str, Any]
# Short names that mean the gold answer. Extend only from dev errors, never from test.
ALIASES = {"fed": "federal reserve"}


def normalize(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    return " ".join(w for w in words if w not in ("a", "an", "the"))


def is_refusal(answer: str) -> bool:
    return normalize(answer).startswith("insufficient")


def is_correct(answer: str, gold: str) -> bool:
    a, g = normalize(answer), normalize(gold)
    a = ALIASES.get(a, a)
    if g in ("yes", "no"):
        return a.split()[:1] == [g]
    if is_refusal(gold):
        return is_refusal(answer)
    # "Sam Bankman-Fried, FTX founder" is fine, a long list of candidates is not.
    return f" {g} " in f" {a} " and len(a.split()) <= len(g.split()) + 5


def evidence_recall(q: Question, seen: list[tuple[str, str]]) -> dict[str, float | None]:
    """Shares of gold articles and of gold facts among everything the system retrieved."""
    if not q.evidence:
        return {"article_recall": None, "fact_recall": None}
    titles = {title for title, _ in seen}
    texts = [normalize(text) for _, text in seen]
    articles = {title for title, _ in q.evidence}
    facts = [any(normalize(fact) in t for t in texts) for _, fact in q.evidence]
    return {
        "article_recall": len(articles & titles) / len(articles),
        "fact_recall": sum(facts) / len(facts),
    }


def make_row(q: Question, system: str, r: Result) -> Row:
    return {
        "qid": q.id,
        "type": q.type,
        "system": system,
        "correct": is_correct(r.answer, q.answer),
        "answer": r.answer,
        "gold": q.answer,
        **evidence_recall(q, r.seen),
        "steps": r.steps,
        "stop": r.stop,
        "calls": r.usage.calls,
        "tokens": r.usage.prompt_tokens + r.usage.completion_tokens,
        "seconds": round(r.usage.seconds, 1),
        "question": q.text,
        "trace": r.trace,
    }


def run(questions: list[Question], systems: dict[str, Any], path: Path, workers: int) -> list[Row]:
    """Appends one line per answer, so an interrupted run continues where it stopped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_rows(path)
    done = {(r["qid"], r["system"]) for r in rows}
    jobs = [(q, name) for q in questions for name in systems if (q.id, name) not in done]
    lock = threading.Lock()

    def job(item: tuple[Question, str]) -> None:
        q, name = item
        row = make_row(q, name, systems[name].answer(q.text))
        with lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            mark = "+" if row["correct"] else "-"
            print(f"{len(rows):>4} {mark} {q.type:<10} {name:<11} {row['answer'][:50]}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(job, jobs))
    return rows


def load_rows(path: Path) -> list[Row]:
    """Saved answers, scored with the current rules: a scoring fix needs no new run."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    return [{**r, "correct": is_correct(r["answer"], r["gold"])} for r in rows]


def _mean(values: list[float | None]) -> str:
    known = [v for v in values if v is not None]
    return f"{st.mean(known):.2f}" if known else "-"


def report(rows: list[Row]) -> str:
    systems = [s for s in SYSTEMS if any(r["system"] == s for r in rows)]
    types = sorted({r["type"] for r in rows})
    head = ["system", "accuracy", *types, "refused", "article recall", "fact recall", "tokens"]
    head += ["calls"]
    lines = [
        f"| {' | '.join(head)} |",
        "|" + "---|" * len(head),
    ]
    for s in systems:
        g = [r for r in rows if r["system"] == s]
        cells = [f"{st.mean(r['correct'] for r in g):.0%}"]
        for t in types:
            c = [r["correct"] for r in g if r["type"] == t]
            cells.append(f"{sum(c)}/{len(c)}")
        # "Insufficient information" although the question has an answer.
        refused = [is_refusal(r["answer"]) for r in g if not is_refusal(r["gold"])]
        cells.append(f"{sum(refused)}/{len(refused)}")
        cells += [_mean([r[m] for r in g]) for m in ("article_recall", "fact_recall")]
        cells += [
            f"{st.mean(r['tokens'] for r in g):,.0f}",
            f"{st.mean(r['calls'] for r in g):.1f}",
        ]
        lines.append(f"| {s} | {' | '.join(cells)} |")
    if "bm25" in systems:
        others = [s for s in systems if s not in ("closed_book", "bm25")]
        lines += ["", *(f"- {paired(rows, s, 'bm25')}" for s in others)]
    return "\n".join(lines)


def paired(rows: list[Row], a: str, b: str) -> str:
    """Accuracy difference with a 95% interval: bootstrap over questions both systems answered."""
    by = {(r["system"], r["qid"]): r["correct"] for r in rows}
    ids = sorted({q for s, q in by if s == a} & {q for s, q in by if s == b})
    d = [by[a, q] - by[b, q] for q in ids]
    rng = random.Random(0)
    boot = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(5000))
    return (
        f"{a} - {b}: {st.mean(d):+.0%} (95% interval {boot[125]:+.0%} to {boot[4874]:+.0%}); "
        f"only {a} right: {d.count(1)}, only {b} right: {d.count(-1)}, n={len(d)}"
    )


def retrieval_report(questions: list[Question], retrievers: dict[str, Retriever]) -> str:
    lines = ["| retriever | k | article recall | fact recall |", "|---|---|---|---|"]
    for name, retriever in retrievers.items():
        ranked = {q.id: retriever.search(q.text, 20) for q in questions}
        for k in (4, 8, 20):
            m = [
                evidence_recall(q, [(c.article.title, c.text) for c in ranked[q.id][:k]])
                for q in questions
            ]
            cells = [_mean([x[key] for x in m]) for key in ("article_recall", "fact_recall")]
            lines.append(f"| {name} | {k} | {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(prog="ladder", description=__doc__)
    p.add_argument("--split", choices=tuple(SPLITS), default="dev")
    p.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    p.add_argument("--out", type=Path, required=True, help="run directory; reuse it to resume")
    p.add_argument("--workers", type=int, default=1, help="parallel questions (server slots)")
    p.add_argument("--retrieval-only", action="store_true", help="recall at k, no LLM")
    args = p.parse_args()

    questions = select(load_questions(), args.split)
    articles = load_articles()
    chunks = [c for a in articles for c in chunk_article(a)]
    bm25 = BM25(chunks)
    dense = Dense(chunks, Embedder())
    hybrid = Hybrid(bm25, dense)
    if args.retrieval_only:
        print(f"{len(articles)} articles, {len(chunks)} chunks\n")
        print(retrieval_report(questions, {"bm25": bm25, "dense": dense, "hybrid": hybrid}))
        return

    llm = LLM()
    available = {
        "closed_book": lambda: ClosedBook(llm),
        "bm25": lambda: RAG(llm, bm25),
        "bm25_k20": lambda: RAG(llm, bm25, k=20),  # about the token budget of the agent
        "dense": lambda: RAG(llm, dense),
        "hybrid": lambda: RAG(llm, hybrid),
        "agent": lambda: Agent(llm, bm25, articles),
        "agent_persistent": lambda: Agent(llm, bm25, articles, persistent=True),
        "agent_hybrid": lambda: Agent(llm, hybrid, articles, persistent=True),
    }
    systems = {name: available[name]() for name in args.systems}
    args.out.mkdir(parents=True, exist_ok=True)
    config = {"dataset": DATASET, "revision": REVISION, "split": args.split, "model": llm.model}
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    table = report(run(questions, systems, args.out / "rows.jsonl", args.workers))
    (args.out / "summary.md").write_text(table + "\n")
    print(f"\n{table}")


if __name__ == "__main__":
    main()
