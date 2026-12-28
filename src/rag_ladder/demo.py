"""One question, three systems side by side: `python -m rag_ladder.demo`, then open the page."""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from openai import OpenAIError

from rag_ladder.data import Question, chunk_article, load_articles, load_questions, select
from rag_ladder.evaluate import evidence_recall, is_correct
from rag_ladder.llm import LLM
from rag_ladder.retrievers import BM25
from rag_ladder.systems import RAG, Agent, Result

PAGE = Path(__file__).with_name("demo.html")
PORT = 8090


def describe(r: Result, q: Question | None) -> dict[str, Any]:
    """What the page shows. Correctness and facts are known only for dataset questions."""
    articles: dict[str, dict[str, Any]] = {}
    for title, _ in r.seen:
        articles.setdefault(title, {"title": title, "excerpts": 0, "facts": 0})["excerpts"] += 1
    out = {
        "answer": r.answer,
        "reasoning": re.sub(r"\**Answer:.*", "", r.trace[-1]["llm"], flags=re.S).strip(),
        "searches": [
            json.loads(t["tool"]["arguments"]).get("query", t["tool"]["name"])
            for t in r.trace
            if "tool" in t and t["titles"]
        ],
        "tokens": r.usage.prompt_tokens + r.usage.completion_tokens,
        "seconds": round(r.usage.seconds, 1),
        "correct": None,
        "facts": None,
    }
    if q:
        out["correct"] = is_correct(r.answer, q.answer)
    if q and q.evidence:
        for title, fact in q.evidence:
            one = Question(q.id, q.text, q.answer, q.type, ((title, fact),))
            for article in articles.values():
                texts = [s for s in r.seen if s[0] == article["title"]]
                article["facts"] += int(evidence_recall(one, texts)["fact_recall"])
        found = round(evidence_recall(q, r.seen)["fact_recall"] * len(q.evidence))
        out["facts"] = [found, len(q.evidence)]
    return {**out, "articles": list(articles.values())}


class Demo:
    def __init__(self) -> None:
        questions = load_questions()
        articles = load_articles()
        bm25 = BM25([c for a in articles for c in chunk_article(a)])
        self.llm = LLM()
        self.systems = {
            "bm25": RAG(self.llm, bm25),
            "bm25_k20": RAG(self.llm, bm25, k=20),
            "agent": Agent(self.llm, bm25, articles),
        }
        self.known = {q.text: q for q in questions}
        # All dev questions, not a selection of good ones.
        self.examples = [
            {"type": q.type, "text": q.text, "gold": q.answer} for q in select(questions, "dev")
        ]

    def ask(self, system: str, question: str) -> dict[str, Any]:
        return describe(self.systems[system].answer(question), self.known.get(question))


def make_handler(demo: Demo) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json(self, status: int, data: Any) -> None:
            self.reply(status, json.dumps(data, ensure_ascii=False).encode())

        def do_GET(self) -> None:
            if self.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html")
            elif self.path == "/examples":
                self.json(200, demo.examples)
            else:
                self.json(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                system, question = data["system"], data["question"].strip()
                if system not in demo.systems or not question:
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                self.json(400, {"error": "expected a known system and a question"})
                return
            try:
                self.json(200, demo.ask(system, question))
            except OpenAIError as e:
                self.json(502, {"error": f"Model server at {demo.llm.base_url}: {e}"})

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(Demo()))
    print(f"open http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
