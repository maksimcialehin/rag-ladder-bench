# rag-ladder

**When does an agent pay off over plain search?** Systems of growing complexity answer the same
questions; each step of the ladder adds one thing, and the result is accuracy against cost.

| Step | System | Status |
|---|---|---|
| 0 | `closed_book`: no search, shows what the model remembers | done |
| 1 | `bm25`: one keyword search, one LLM call | done |
| 2 | `dense`: embeddings | planned |
| 3 | `hybrid`: both, with a reranker | planned |
| 4 | `agent`: `search` and `read_article` tools, up to 8 steps | done |
| 5 | `router`: plain search first, the agent only when needed | planned |

## Data

[MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (ODC-BY), pinned to one
revision: 609 news articles, 2556 questions with short answers and evidence. Each question type
has an equal share. `dev` (40 questions) is for tuning prompts, `test` (200 others) for results.

## Pilot on dev

Gemma 4 E4B (Q4_0, llama-server). 40 questions, so this only checks the setup.

| system | accuracy | comparison | inference | null | temporal | article recall | fact recall | tokens | calls |
|---|---|---|---|---|---|---|---|---|---|
| closed_book | 45% | 1/10 | 6/10 | 9/10 | 2/10 | 0.00 | 0.00 | 198 | 1.0 |
| bm25 | 70% | 6/10 | 7/10 | 10/10 | 5/10 | 0.81 | 0.60 | 2,320 | 1.0 |
| agent | 75% | 6/10 | 8/10 | 10/10 | 6/10 | 0.73 | 0.57 | 4,557 | 2.8 |

agent - bm25: +5% (95% interval -5% to +15%); only agent right: 3, only bm25 right: 1, n=40

- **No proven difference yet:** the agent is at most one question ahead per type, for twice the
  tokens, and the interval includes zero.
- **The model remembers a lot:** without any search it gets 6/10 inference questions.
- **The agent is underused:** 1-3 searches, it never called `read_article`, and it retrieved less
  of the evidence than one search with the full question.
- **Some comparison and temporal labels are debatable** ("Consistently" against "Yes", whether a
  narrative "changed"), so inference and null questions carry the conclusions.

## Run

```bash
uv sync
uv run ladder --out results/dev-e4b --retrieval-only   # BM25 recall, no LLM
llama-server -hf google/gemma-4-E4B-it-qat-q4_0-gguf --port 8082 --n-gpu-layers 99 \
  --jinja --reasoning off --no-mmproj -c 98304 -np 3 --cache-ram 0
uv run ladder --out results/dev-e4b --workers 3        # resumes, 3.5 min on an RTX 4060 Laptop
```

`--cache-ram 0` matters: the default prompt cache takes up to 8 GB of RAM. Any OpenAI-compatible
API works through `LADDER_BASE_URL`, `LADDER_MODEL` and `LADDER_API_KEY`.

## Layout

```
data.py         articles, questions, splits, chunks
retrievers.py   search(query, k): BM25
systems.py      answer(question): ClosedBook, RAG, Agent
evaluate.py     scoring without an LLM judge, tables, CLI
```
