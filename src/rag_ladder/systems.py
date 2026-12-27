"""Systems share one method: answer(question) -> Result. All use the same answer format."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from rag_ladder.data import Article, Chunk
from rag_ladder.llm import LLM, Usage
from rag_ladder.retrievers import Retriever

INSUFFICIENT = "Insufficient information."

FORMAT = f"""\
Reason in one to three sentences, then finish with one line:
Answer: <a name, one word or a short phrase; Yes or No for yes/no questions>
If the information needed is missing, that line must be: Answer: {INSUFFICIENT}"""

CLOSED_BOOK_PROMPT = f"Answer the question about news from late 2023 from memory.\n{FORMAT}"

RAG_PROMPT = f"""\
Answer the question using only the news excerpts given. Each starts with
[title | source | date].
{FORMAT}"""

AGENT_PROMPT = f"""\
Answer the question using only a collection of news articles, which you access with the tools.
Questions usually combine facts from two to four articles: search for each fact separately, with
short specific queries, and check every article the question mentions before you answer.
{FORMAT}"""

PERSISTENT_PROMPT = f"""\
Answer the question using only a collection of news articles, which you access with the tools.
Questions usually combine facts from two to four articles. Work like this:
1. Make a separate search for every source, event or claim the question names; put the source name
   and the topic into the query.
2. If the right article is found but the excerpt lacks the detail, open it with read_article.
3. Say that information is missing only after at least three different searches failed.
{FORMAT}"""

FORCE_ANSWER = "No more tool calls are possible. Give the final answer now, in the required format."
NUDGE = "Either call a tool or finish with the line `Answer: ...`."

KEEP_SEARCHING = (
    "You have made only a few searches. Search again with different words for each source or claim "
    "in the question that you have not found yet, then give the final answer."
)
MIN_STEPS_TO_REFUSE = 3

READ_WORDS = 1500


@dataclass
class Result:
    answer: str
    usage: Usage
    # Everything retrieved: (article title, text shown to the model).
    seen: list[tuple[str, str]] = field(default_factory=list)
    steps: int = 0
    stop: str = "answered"  # answered | max_steps | context
    trace: list[dict[str, Any]] = field(default_factory=list)


def parse_answer(text: str) -> str:
    """Text after the last `Answer:`, or the last line when the model ignored the format."""
    found = re.findall(r"Answer:[ \t*]*([^\n]+)", text)
    lines = [line for line in text.splitlines() if line.strip()]
    raw = found[-1] if found else (lines[-1] if lines else "")
    return raw.strip(" *`\"'")


class ClosedBook:
    """No search: shows what the model already remembers."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def answer(self, question: str) -> Result:
        r = self.llm.chat(
            [
                {"role": "system", "content": CLOSED_BOOK_PROMPT},
                {"role": "user", "content": question},
            ]
        )
        return Result(parse_answer(r.content), r.usage, trace=[{"llm": r.content}])


class RAG:
    """One search with the question as the query, one LLM call."""

    def __init__(self, llm: LLM, retriever: Retriever, k: int = 8) -> None:
        self.llm, self.retriever, self.k = llm, retriever, k

    def answer(self, question: str) -> Result:
        chunks = self.retriever.search(question, self.k)
        context = "\n\n".join(c.render() for c in chunks)
        r = self.llm.chat(
            [
                {"role": "system", "content": RAG_PROMPT},
                {"role": "user", "content": f"Excerpts:\n\n{context}\n\nQuestion: {question}"},
            ]
        )
        return Result(
            parse_answer(r.content),
            r.usage,
            seen=[(c.article.title, c.text) for c in chunks],
            trace=[{"retrieved": [c.article.title for c in chunks]}, {"llm": r.content}],
        )


def _tool(name: str, description: str, required: str, **params: dict) -> dict:
    schema = {"type": "object", "properties": params, "required": [required]}
    function = {"name": name, "description": description, "parameters": schema}
    return {"type": "function", "function": function}


TOOLS = [
    _tool(
        "search",
        "Search the news articles. Returns the best excerpts with title, source and date.",
        "query",
        query={"type": "string"},
    ),
    _tool(
        "read_article",
        f"Read an article by its exact title, {READ_WORDS} words at a time.",
        "title",
        title={"type": "string"},
        start_word={"type": "integer", "description": "where to continue, default 0"},
    ),
]


class Agent:
    """The model decides what to search and read, and when to stop.

    `persistent`: asks for one search per claim, and an early refusal is sent back once.
    """

    def __init__(
        self,
        llm: LLM,
        retriever: Retriever,
        articles: list[Article],
        k: int = 5,
        max_steps: int = 8,
        max_context: int = 20_000,
        persistent: bool = False,
    ) -> None:
        self.llm, self.retriever, self.k = llm, retriever, k
        self.articles = {a.title.lower(): a for a in articles}
        self.max_steps, self.max_context = max_steps, max_context
        self.persistent = persistent

    def answer(self, question: str) -> Result:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": PERSISTENT_PROMPT if self.persistent else AGENT_PROMPT,
            },
            {"role": "user", "content": question},
        ]
        out = Result("", Usage())
        nudged = False
        pushed = not self.persistent
        while True:
            force = out.stop != "answered"
            r = self.llm.chat(messages, tools=None if force else TOOLS)
            out.usage.add(r.usage)
            out.trace.append({"llm": r.content, "tool_calls": r.tool_calls})
            if force or not r.tool_calls:
                if not force and not nudged and "Answer:" not in r.content:
                    nudged = True
                    messages.append({"role": "assistant", "content": r.content})
                    messages.append({"role": "user", "content": NUDGE})
                    continue
                out.answer = parse_answer(r.content)
                refused = out.answer.lower().startswith("insufficient")
                if refused and not force and not pushed and out.steps < MIN_STEPS_TO_REFUSE:
                    pushed = True
                    messages.append({"role": "assistant", "content": r.content})
                    messages.append({"role": "user", "content": KEEP_SEARCHING})
                    continue
                return out

            out.steps += 1
            calls = [
                {
                    "id": c["id"] or f"call_{out.steps}_{i}",
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for i, c in enumerate(r.tool_calls)
            ]
            messages.append({"role": "assistant", "content": r.content, "tool_calls": calls})
            for c in calls:
                text, seen = self.call_tool(c["function"]["name"], c["function"]["arguments"])
                out.seen += seen
                out.trace.append({"tool": c["function"], "titles": [t for t, _ in seen]})
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            if out.steps >= self.max_steps:
                out.stop = "max_steps"
            elif r.usage.prompt_tokens > self.max_context:
                out.stop = "context"
            if out.stop != "answered":
                messages.append({"role": "user", "content": FORCE_ANSWER})

    def call_tool(self, name: str, raw_args: str) -> tuple[str, list[tuple[str, str]]]:
        """Returns (text for the model, what was seen). Mistakes are explained to the model."""
        try:
            args = json.loads(raw_args)
            if name == "search":
                chunks: list[Chunk] = self.retriever.search(str(args["query"]), self.k)
                text = "\n\n".join(c.render() for c in chunks) or "nothing found"
                return text, [(c.article.title, c.text) for c in chunks]
            if name == "read_article":
                article = self.articles.get(str(args["title"]).strip().lower())
                if article is None:
                    return "error: no article with this exact title; use search", []
                words = article.body.split()
                start = max(0, int(args.get("start_word") or 0))
                text = " ".join(words[start : start + READ_WORDS])
                end = min(start + READ_WORDS, len(words))
                head = f"[{article.title} | {article.source} | {article.date}]"
                return f"{head} words {start}-{end} of {len(words)}\n{text}", [
                    (article.title, text)
                ]
            return f"error: unknown tool {name}", []
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as e:
            return f"error: bad arguments ({type(e).__name__}: {e})", []
