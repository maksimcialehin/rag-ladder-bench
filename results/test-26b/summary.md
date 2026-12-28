| system | accuracy | comparison | inference | null | temporal | refused | article recall | fact recall | tokens | calls |
|---|---|---|---|---|---|---|---|---|---|---|
| closed_book | 56% | 10/50 | 45/50 | 33/50 | 24/50 | 49/150 | 0.00 | 0.00 | 210 | 1.0 |
| bm25 | 56% | 25/50 | 29/50 | 50/50 | 8/50 | 72/150 | 0.71 | 0.55 | 2,355 | 1.0 |
| bm25_k20 | 66% | 31/50 | 40/50 | 50/50 | 12/50 | 51/150 | 0.85 | 0.69 | 5,526 | 1.0 |
| agent | 79% | 36/50 | 49/50 | 48/50 | 25/50 | 16/150 | 0.78 | 0.60 | 20,019 | 4.1 |

- bm25_k20 - bm25: +10% (95% interval +6% to +16%); only bm25_k20 right: 25, only bm25 right: 4, n=200
- agent - bm25: +23% (95% interval +16% to +30%); only agent right: 53, only bm25 right: 7, n=200
