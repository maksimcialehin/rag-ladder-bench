| system | accuracy | comparison | inference | null | temporal | article recall | fact recall | tokens | calls |
|---|---|---|---|---|---|---|---|---|---|
| closed_book | 45% | 1/10 | 6/10 | 9/10 | 2/10 | 0.00 | 0.00 | 198 | 1.0 |
| bm25 | 70% | 6/10 | 7/10 | 10/10 | 5/10 | 0.81 | 0.60 | 2,320 | 1.0 |
| agent | 75% | 6/10 | 8/10 | 10/10 | 6/10 | 0.73 | 0.57 | 4,557 | 2.8 |

agent - bm25: +5% (95% interval -5% to +15%); only agent right: 3, only bm25 right: 1, n=40
