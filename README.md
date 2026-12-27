# rag-ladder

**What pays off more: better search, more context or an agent?** Systems of growing complexity
answer the same questions; the result is accuracy against cost in tokens.

| System | What it adds |
|---|---|
| `closed_book` | no search: what the model remembers |
| `bm25` | keyword search, 8 excerpts, one LLM call |
| `bm25_k20` | 20 excerpts: more context instead of an agent |
| `dense` | embeddings (bge-small-en-v1.5) instead of keywords |
| `hybrid` | both, reciprocal rank fusion |
| `agent` | the model searches and reads articles itself, up to 8 steps |
| `agent_persistent` | one search per claim; an early refusal is sent back once |
| `agent_hybrid` | the same with hybrid search |

## Data

[MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (ODC-BY), pinned to one
revision: 609 news articles, 2556 questions with short answers and evidence. Each question type
has an equal share. `dev` (40 questions) is for tuning prompts, `search` (400) for
comparing retrievers without an LLM, `test` (200) for final results. They never overlap.

## Results on dev

Gemma 4 E4B (Q4_0, llama-server), 40 questions. Small on purpose: this is for tuning, the final
numbers will come from the 200 `test` questions.

| system | accuracy | comparison | inference | null | temporal | article recall | fact recall | tokens | calls |
|---|---|---|---|---|---|---|---|---|---|
| closed_book | 45% | 1/10 | 6/10 | 9/10 | 2/10 | 0.00 | 0.00 | 198 | 1.0 |
| bm25 | 70% | 6/10 | 7/10 | 10/10 | 5/10 | 0.81 | 0.60 | 2,320 | 1.0 |
| bm25_k20 | 72% | 7/10 | 9/10 | 9/10 | 4/10 | 0.88 | 0.74 | 5,424 | 1.0 |
| dense | 48% | 2/10 | 5/10 | 10/10 | 2/10 | 0.70 | 0.49 | 2,277 | 1.0 |
| hybrid | 65% | 4/10 | 7/10 | 10/10 | 5/10 | 0.79 | 0.62 | 2,261 | 1.0 |
| agent | 75% | 6/10 | 8/10 | 10/10 | 6/10 | 0.73 | 0.57 | 4,557 | 2.8 |
| agent_persistent | 68% | 5/10 | 9/10 | 9/10 | 4/10 | 0.79 | 0.59 | 7,853 | 3.6 |
| agent_hybrid | 72% | 6/10 | 9/10 | 8/10 | 6/10 | 0.80 | 0.62 | 8,397 | 3.7 |

- bm25_k20 - bm25: +2% (95% interval -8% to +12%); only bm25_k20 right: 3, only bm25 right: 2, n=40
- dense - bm25: -22% (95% interval -38% to -8%); only dense right: 1, only bm25 right: 10, n=40
- hybrid - bm25: -5% (95% interval -18% to +8%); only hybrid right: 2, only bm25 right: 4, n=40
- agent - bm25: +5% (95% interval -5% to +15%); only agent right: 3, only bm25 right: 1, n=40
- agent_persistent - bm25: -2% (95% interval -18% to +12%); only agent_persistent right: 4, only bm25 right: 5, n=40
- agent_hybrid - bm25: +2% (95% interval -12% to +18%); only agent_hybrid right: 5, only bm25 right: 4, n=40

Retrieval alone, on 300 other questions with evidence (`--split search`):

| retriever | article recall @8 | fact recall @8 | fact recall @20 |
|---|---|---|---|
| bm25 | 0.71 | 0.53 | 0.68 |
| dense | 0.59 | 0.40 | 0.57 |
| hybrid | 0.68 | 0.51 | 0.68 |

- **Nothing beats plain BM25 clearly.** Every interval against it includes zero, except for
  `dense`, which is worse.
- **Keywords suit this dataset:** questions name sources, people and events. Given the first 12
  words of a gold fact, BM25 has the right excerpt in its top 3 for 120 of 120, `dense` for 60.
- **For the price of an agent, 20 excerpts find more:** fact recall 0.74 against 0.57.
- **Retrieval is only half of the problem.** With every gold fact retrieved, accuracy is 72%:
  12/13 on inference, 21/27 on comparison, 24/39 on temporal questions (all RAG systems).
- **A stricter prompt costs more and does not help:** the agent hardly ever opens an article.
- **Some comparison and temporal labels are debatable:** in 4 of the 6 questions that every system
  fails, all the evidence was found by `bm25_k20`.

## Run

```bash
uv sync
uv run ladder --out results/dev-e4b --retrieval-only   # recall at k, no LLM
llama-server -hf google/gemma-4-E4B-it-qat-q4_0-gguf --port 8082 --n-gpu-layers 99 \
  --jinja --reasoning off --no-mmproj -c 98304 -np 3 --cache-ram 0
uv run ladder --out results/dev-e4b --workers 3        # resumes; about 14 min on an RTX 4060 Laptop
```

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
```
