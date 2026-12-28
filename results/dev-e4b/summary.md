| system | accuracy | comparison | inference | null | temporal | refused | article recall | fact recall | tokens | calls |
|---|---|---|---|---|---|---|---|---|---|---|
| closed_book | 45% | 1/10 | 6/10 | 9/10 | 2/10 | 16/30 | 0.00 | 0.00 | 198 | 1.0 |
| bm25 | 70% | 6/10 | 7/10 | 10/10 | 5/10 | 7/30 | 0.81 | 0.60 | 2,320 | 1.0 |
| bm25_k20 | 72% | 7/10 | 9/10 | 9/10 | 4/10 | 4/30 | 0.88 | 0.74 | 5,424 | 1.0 |
| dense | 48% | 2/10 | 5/10 | 10/10 | 2/10 | 14/30 | 0.70 | 0.49 | 2,277 | 1.0 |
| hybrid | 65% | 4/10 | 7/10 | 10/10 | 5/10 | 7/30 | 0.79 | 0.62 | 2,261 | 1.0 |
| agent | 75% | 6/10 | 8/10 | 10/10 | 6/10 | 5/30 | 0.73 | 0.57 | 4,557 | 2.8 |
| agent_persistent | 68% | 5/10 | 9/10 | 9/10 | 4/10 | 5/30 | 0.79 | 0.59 | 7,853 | 3.6 |
| agent_hybrid | 72% | 6/10 | 9/10 | 8/10 | 6/10 | 5/30 | 0.80 | 0.62 | 8,397 | 3.7 |

- bm25_k20 - bm25: +2% (95% interval -8% to +12%); only bm25_k20 right: 3, only bm25 right: 2, n=40
- dense - bm25: -22% (95% interval -38% to -8%); only dense right: 1, only bm25 right: 10, n=40
- hybrid - bm25: -5% (95% interval -18% to +8%); only hybrid right: 2, only bm25 right: 4, n=40
- agent - bm25: +5% (95% interval -5% to +15%); only agent right: 3, only bm25 right: 1, n=40
- agent_persistent - bm25: -2% (95% interval -18% to +12%); only agent_persistent right: 4, only bm25 right: 5, n=40
- agent_hybrid - bm25: +2% (95% interval -12% to +18%); only agent_hybrid right: 5, only bm25 right: 4, n=40
