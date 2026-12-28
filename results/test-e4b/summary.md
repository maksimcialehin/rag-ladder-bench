| system | accuracy | comparison | inference | null | temporal | refused | article recall | fact recall | tokens | calls |
|---|---|---|---|---|---|---|---|---|---|---|
| closed_book | 57% | 8/50 | 42/50 | 47/50 | 18/50 | 68/150 | 0.00 | 0.00 | 196 | 1.0 |
| bm25 | 71% | 32/50 | 39/50 | 50/50 | 21/50 | 34/150 | 0.71 | 0.55 | 2,353 | 1.0 |
| bm25_k20 | 77% | 34/50 | 46/50 | 50/50 | 24/50 | 18/150 | 0.85 | 0.69 | 5,518 | 1.0 |
| dense | 61% | 22/50 | 30/50 | 50/50 | 20/50 | 50/150 | 0.61 | 0.43 | 2,289 | 1.0 |
| hybrid | 68% | 30/50 | 37/50 | 50/50 | 20/50 | 38/150 | 0.71 | 0.53 | 2,336 | 1.0 |
| agent | 72% | 30/50 | 38/50 | 50/50 | 27/50 | 24/150 | 0.71 | 0.52 | 4,101 | 2.7 |

- bm25_k20 - bm25: +6% (95% interval +0% to +12%); only bm25_k20 right: 22, only bm25 right: 10, n=200
- dense - bm25: -10% (95% interval -17% to -3%); only dense right: 16, only bm25 right: 36, n=200
- hybrid - bm25: -2% (95% interval -8% to +3%); only hybrid right: 13, only bm25 right: 18, n=200
- agent - bm25: +2% (95% interval -6% to +8%); only agent right: 27, only bm25 right: 24, n=200
