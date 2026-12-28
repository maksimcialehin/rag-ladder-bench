import json

import numpy as np
import pytest

from rag_ladder import evaluate
from rag_ladder.data import Article, Question, chunk_article, select
from rag_ladder.demo import describe
from rag_ladder.evaluate import evidence_recall, is_correct, paired, report, run
from rag_ladder.llm import Reply, Usage
from rag_ladder.retrievers import BM25, Dense, Hybrid
from rag_ladder.systems import RAG, Agent, parse_answer

ARTICLES = [
    Article("Alpha buys Beta", "The Verge", "2023-10-01", "Alpha paid ten dollars.\nBeta agreed."),
    Article("Gamma trial", "TechCrunch", "2023-11-02", "Gamma founder Ann Lee faces a trial."),
    Article("Weather", "BBC", "2023-12-03", "Rain is expected in the north."),
]
CHUNKS = [c for a in ARTICLES for c in chunk_article(a)]


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        r = self.replies.pop(0)
        if isinstance(r, str):
            return Reply(r, [], Usage(1, 100, 10, 0.1))
        calls = [{"id": "x", "name": n, "arguments": json.dumps(a)} for n, a in r]
        return Reply("", calls, Usage(1, 100, 10, 0.1))


def question(id=0, type="inference", answer="Ann Lee", evidence=()):
    return Question(id, "Who faces a trial?", answer, type, evidence)


@pytest.mark.parametrize(
    ("answer", "gold", "ok"),
    [
        ("Yes, both do", "Yes", True),
        ("No", "no", True),
        ("Not sure, yes", "Yes", False),
        ("Insufficient information", "Insufficient information.", True),
        ("The Verge", "Verge", True),
        ("Sam Bankman-Fried, FTX founder", "Sam Bankman-Fried", True),
        ("Fed", "The Federal Reserve", True),
        ("Googleplex", "Google", False),
        ("Apple, Amazon, Meta, Microsoft, Netflix, Nvidia or Google", "Google", False),
        ("", "Yes", False),
    ],
)
def test_is_correct(answer, gold, ok):
    assert is_correct(answer, gold) is ok


def test_parse_answer():
    assert parse_answer("Because.\n**Answer:** **Ann Lee**") == "Ann Lee"
    assert parse_answer("Answer: A\nmore\nAnswer: B") == "B"
    assert parse_answer("thinking\nAnn Lee") == "Ann Lee"
    assert parse_answer("") == ""


def test_chunks_keep_all_words_and_the_size_limit():
    body = "\n".join(["one two three"] * 5 + [" ".join(["long"] * 25)])
    chunks = chunk_article(Article("t", "s", "d", body), max_words=10)
    assert " ".join(c.text for c in chunks).split() == body.split()
    assert all(len(c.text.split()) <= 10 for c in chunks)


def test_splits_are_balanced_fixed_and_disjoint():
    qs = [question(i, t) for i, t in enumerate(["null", "temporal"] * 80)]
    dev, test = select(qs, "dev"), select(qs, "test")
    assert len(dev) == 20 and len(test) == 100
    assert not {q.id for q in dev} & {q.id for q in test}
    assert dev == select(qs, "dev")


def test_bm25_matches_source_and_text():
    index = BM25(CHUNKS)
    assert index.search("TechCrunch trial", 1)[0].article.title == "Gamma trial"
    assert index.search("zzz", 3) == []


class FakeEmbedder:
    """One dimension per topic word."""

    def embed_query(self, text):
        return np.array([w in text.lower() for w in ("alpha", "gamma", "rain")], dtype=float)

    def embed_cached(self, texts):
        return np.array([self.embed_query(t) for t in texts])


def test_dense_and_hybrid():
    dense = Dense(CHUNKS, FakeEmbedder())
    assert dense.search("rain?", 1)[0].article.title == "Weather"
    # BM25 finds only the trial, dense only the weather: fusion keeps both on top.
    hybrid = Hybrid(BM25(CHUNKS), dense)
    top = {c.article.title for c in hybrid.search("trial rain", 2)}
    assert top == {"Gamma trial", "Weather"}
    found = hybrid.search("trial rain", 10)
    assert len(found) == len(set(found)) == len(CHUNKS)


def test_persistent_agent_sends_an_early_refusal_back_once():
    refusal = "Answer: Insufficient information."
    search = [("search", {"query": "Gamma"})]
    llm = FakeLLM(search, refusal, search, "Answer: Ann Lee")
    r = Agent(llm, BM25(CHUNKS), ARTICLES, persistent=True).answer("Who?")
    assert (r.answer, r.steps) == ("Ann Lee", 2)
    llm = FakeLLM(refusal, refusal)
    assert Agent(llm, BM25(CHUNKS), ARTICLES, persistent=True).answer("?").usage.calls == 2
    llm = FakeLLM(refusal)
    assert Agent(llm, BM25(CHUNKS), ARTICLES).answer("?").usage.calls == 1


def test_evidence_recall():
    q = question(evidence=(("Gamma trial", "Ann Lee faces a trial."), ("Weather", "Snow.")))
    seen = [("Gamma trial", "Gamma founder Ann  Lee faces a trial."), ("Weather", "Rain.")]
    assert evidence_recall(q, seen) == {"article_recall": 1.0, "fact_recall": 0.5}
    assert evidence_recall(question(type="null"), seen)["fact_recall"] is None


def test_rag_uses_one_call():
    llm = FakeLLM("It says so.\nAnswer: Ann Lee")
    r = RAG(llm, BM25(CHUNKS), k=1).answer("Gamma founder trial?")
    assert r.answer == "Ann Lee" and r.usage.calls == 1
    assert "[Gamma trial | TechCrunch | 2023-11-02]" in llm.calls[0]["messages"][1]["content"]


def test_agent_searches_reads_and_answers():
    llm = FakeLLM(
        [("search", {"query": "Gamma founder"})],
        [("read_article", {"title": "gamma trial"}), ("read_article", {"title": "nope"})],
        "Found.\nAnswer: Ann Lee",
    )
    r = Agent(llm, BM25(CHUNKS), ARTICLES).answer("Who?")
    assert (r.answer, r.steps, r.stop, r.usage.calls) == ("Ann Lee", 2, "answered", 3)
    tool_texts = [m["content"] for m in llm.calls[-1]["messages"] if m["role"] == "tool"]
    assert "words 0-7 of 7" in tool_texts[1] and tool_texts[2].startswith("error")


def test_agent_is_forced_to_answer_when_steps_run_out():
    llm = FakeLLM([("search", {"query": "a"})], [("search", {"wrong": 1})], "Answer: No")
    r = Agent(llm, BM25(CHUNKS), ARTICLES, max_steps=2).answer("Who?")
    assert (r.answer, r.stop) == ("No", "max_steps")
    assert llm.calls[-1]["tools"] is None


def test_agent_is_nudged_once():
    llm = FakeLLM("Let me search.", "I give up")
    assert Agent(llm, BM25(CHUNKS), ARTICLES).answer("Who?").answer == "I give up"


def test_run_resumes_and_reports(tmp_path):
    class Fixed:
        def __init__(self, answer):
            self.text, self.n = answer, 0

        def answer(self, _):
            self.n += 1
            return evaluate.Result(self.text, Usage(1, 10, 5, 0.1))

    systems = {"bm25": Fixed("No"), "agent": Fixed("Ann Lee")}
    qs, path = [question(0), question(1)], tmp_path / "rows.jsonl"
    run(qs[:1], systems, path, workers=2)
    rows = run(qs, systems, path, workers=2)
    assert len(rows) == 4 and systems["agent"].n == 2
    assert "| agent | 100% | 2/2 |" in report(rows)
    assert "+100%" in paired(rows, "agent", "bm25")


def test_report_counts_refusals_only_when_an_answer_exists():
    no = "Insufficient information."
    row = dict(system="bm25", correct=False, article_recall=None, fact_recall=None)
    row |= dict(tokens=1, calls=1)
    rows = [
        {**row, "qid": "1", "type": "null", "answer": no, "gold": no},
        {**row, "qid": "2", "type": "temporal", "answer": no, "gold": "Yes"},
        {**row, "qid": "3", "type": "temporal", "answer": "No", "gold": "Yes"},
    ]
    assert "| 1/2 |" in report(rows)


def test_demo_describes_an_agent_answer():
    llm = FakeLLM([("search", {"query": "Gamma"})], "The founder does.\nAnswer: Ann Lee")
    q = question(evidence=(("Gamma trial", "Ann Lee faces a trial"), ("Weather", "Snow")))
    r = describe(Agent(llm, BM25(CHUNKS), ARTICLES, k=1).answer(q.text), q)
    assert (r["answer"], r["correct"], r["facts"]) == ("Ann Lee", True, [1, 2])
    assert (r["reasoning"], r["searches"], r["tokens"]) == ("The founder does.", ["Gamma"], 220)
    assert r["articles"] == [{"title": "Gamma trial", "excerpts": 1, "facts": 1}]


def test_demo_does_not_judge_unknown_questions():
    r = describe(RAG(FakeLLM("Answer: Ann Lee"), BM25(CHUNKS)).answer("Who?"), None)
    assert r["correct"] is None and r["facts"] is None
