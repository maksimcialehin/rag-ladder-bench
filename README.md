# rag-ladder

**What pays off more: better search, more context or an agent?** Systems of growing complexity
answer the same questions; the result is facts found, accuracy and cost in tokens.

| System | What it adds |
|---|---|
| `closed_book` | no search: what the model remembers |
| `bm25` | keyword search, 8 excerpts, one LLM call |
| `bm25_k20` | 20 excerpts: more context instead of an agent |
| `dense` | embeddings (bge-small-en-v1.5) instead of keywords |
| `hybrid` | both, reciprocal rank fusion |
| `agent` | the model searches and reads articles itself, up to 8 steps |

## Results

Gemma 4 E4B and 26B-A4B (both Q4_0, llama-server) on the same 200 `test` questions, with prompts
and scoring rules frozen after `dev`.

![Facts found, accuracy, refusals and tokens per system and model](results/test.png)

*Refused* counts "Insufficient information" on the 150 questions that do have an answer.

**Gemma 4 E4B** ([full table](results/test-e4b/summary.md))

| system | accuracy | refused | fact recall | tokens |
|---|---|---|---|---|
| closed_book | 57% | 68/150 | - | 196 |
| bm25 | 71% | 34/150 | 0.55 | 2,353 |
| bm25_k20 | 77% | 18/150 | 0.69 | 5,518 |
| dense | 61% | 50/150 | 0.43 | 2,289 |
| hybrid | 68% | 38/150 | 0.53 | 2,336 |
| agent | 72% | 24/150 | 0.52 | 4,101 |

**Gemma 4 26B-A4B** ([full table](results/test-26b/summary.md)); what `dense` and `hybrid` find does
not depend on the model, so they were not repeated

| system | accuracy | refused | fact recall | tokens |
|---|---|---|---|---|
| closed_book | 56% | 49/150 | - | 210 |
| bm25 | 56% | 72/150 | 0.55 | 2,355 |
| bm25_k20 | 66% | 51/150 | 0.69 | 5,526 |
| agent | 79% | 16/150 | 0.60 | 20,019 |

**The best retrieval and the best accuracy are not the same system.**

- **More context finds the most facts.** 20 BM25 excerpts bring 14 points more gold facts than 8
  (95% interval +11 to +18), and 10 points more than even the 26B agent (+5 to +14).
- **Whether the agent wins depends on the model.** With E4B it ties with `bm25_k20` (-4 points of
  accuracy, -11 to +2). With 26B it leads by 12 points (+6 to +19) while finding fewer facts.
- **The difference is mostly refusals.** On the same excerpts 26B refuses 51 answerable questions,
  E4B 18. The 26B agent refuses 16. Of the 33 questions only the agent got right, `bm25_k20`
  refused 27.
- **A bigger model is not automatically better:** with the same excerpts 26B scores 10 points
  below E4B (-16 to -4), and 15 below with 8 excerpts (-20 to -10).
- **The agent overpays when there is nothing to find:** 77% of the 26B agent's tokens went to the 50
  questions without an answer. On the rest it spends 6,189 tokens against 5,502 for `bm25_k20`.
- **Embeddings lose to keywords** (-12 points of facts, -18 to -7), and fusing both adds nothing:
  these questions name sources, people and events.

### How far to trust the accuracy

Less than the facts found. It rewards guessing:

- **Refusing is often the honest answer.** In 43 of the 51 refusals of 26B with `bm25_k20`, some of
  the evidence was indeed missing. The score counts them as errors.
- **Memory:** without any search 26B gets 45 of 50 inference questions; 32 of the 50 answers are
  Google or Sam Bankman-Fried. Its agent gets 49 with half of the facts.
- **Always "Yes"** scores 32/50 on comparison and 26/50 on temporal questions.
- **Prompts differ slightly:** the agent is told that questions combine several articles, plain RAG
  is not. How much of the gap this explains was not measured.

The conclusions hold for this dataset and two models of one family. The scoring rules still reject
a few fair answers ("Warriors" for "Golden State Warriors").

## Demo

One question, three answers side by side, with the articles found and the cost. The example list is
all 40 `dev` questions, not a selection of good ones; any other question works too.

![Three systems answer the same question](docs/demo.jpg)

```bash
uv run python -m rag_ladder.demo   # needs the model server from "Run"; http://127.0.0.1:8090
```

## Data

[MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (ODC-BY), pinned to one
revision: 609 news articles, 2556 questions with short answers and evidence. Each question type
has an equal share. `dev` (40 questions) is for tuning prompts, `search` (400) for
comparing retrievers without an LLM, `test` (200) for final results. They never overlap.

## Tuning on dev

The 40 `dev` questions ([table](results/dev-e4b/summary.md)) led to three decisions:

- `agent_persistent` and `agent_hybrid` were dropped: a stricter prompt cost 1.7-1.8 times the
  tokens of the agent without better answers.
- `bm25_k20` was added to compare the agent with plain search on a similar budget.
- The embedding code was checked: given the first 12 words of a gold fact, BM25 has the right
  excerpt in its top 3 for 120 of 120 facts, `dense` for 60.

## Run

```bash
uv sync
uv run ladder --out results/dev-e4b --retrieval-only   # recall at k, no LLM
llama-server -hf google/gemma-4-E4B-it-qat-q4_0-gguf --port 8082 --n-gpu-layers 99 \
  --jinja --reasoning off --no-mmproj -c 98304 -np 3 --cache-ram 0
uv run ladder --split test --out results/test-e4b --workers 3 \
  --systems closed_book bm25 bm25_k20 dense hybrid agent   # resumes after an interruption
uv run python -m rag_ladder.plot results/test.png results/test-e4b results/test-26b
```

The 26B model does not fit in 8 GB of VRAM; llama-server keeps part of it in RAM (`-c 32768 -np 1
--fit on --fit-target 512`, about 14 GB of RAM). `LADDER_MODEL` sets the name saved with the run.

The first run embeds the corpus on the CPU (about 4 minutes), then reads it from `data/`.
`--cache-ram 0` matters: the default prompt cache takes up to 8 GB of RAM. Any OpenAI-compatible
API works through `LADDER_BASE_URL`, `LADDER_MODEL` and `LADDER_API_KEY`.

## Layout

```
data.py         articles, questions, splits, chunks
embedder.py     bge-small on ONNX Runtime, CPU
retrievers.py   search(query, k): BM25, Dense, Hybrid
systems.py      answer(question): ClosedBook, RAG, Agent
evaluate.py     scoring without an LLM judge, tables, CLI
plot.py         the chart above
demo.py         local page: one question, three systems
```
