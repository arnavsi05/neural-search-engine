### Held-out SciFact results (300 queries)

| Run | Recall@10 | nDCG@10 | Pool recall | Pipeline p50 (ms) | Pipeline p95 (ms) | Reranker p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.7740 | 0.6519 | — | 46.979 | 91.332 | — |
| MiniLM + FAISS | 0.7833 | 0.6451 | — | 14.625 | 21.032 | — |
| BM25 + MiniLM + RRF | 0.8059 | 0.6816 | — | 65.025 | 113.375 | — |
| Cross-encoder reference (50 × batch 1) | 0.8272 | 0.6947 | 0.9397 | 674.779 | 939.064 | 819.734 |
| Cross-encoder batching control (50 × batch 16) | 0.8272 | 0.6947 | 0.9397 | 346.515 | 434.805 | 299.027 |
| Cross-encoder selected (25 × batch 16) | 0.8063 | 0.6847 | 0.8837 | 222.534 | 333.332 | 162.616 |

### Timing by pass

| Run | Pipeline p50 (ms) | Pipeline p95 (ms) | Reranker p50 (ms) | Reranker p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 87.881 / 46.979 / 44.403 | 192.287 / 91.332 / 86.642 | — | — |
| MiniLM + FAISS | 71.278 / 14.625 / 13.279 | 466.628 / 21.032 / 18.139 | — | — |
| BM25 + MiniLM + RRF | 175.147 / 61.960 / 65.025 | 480.268 / 110.189 / 113.375 | — | — |
| Cross-encoder reference (50 × batch 1) | 783.370 / 674.779 / 658.421 | 1899.529 / 939.064 / 839.229 | 696.401 / 603.377 / 583.719 | 1667.379 / 819.734 / 752.792 |
| Cross-encoder batching control (50 × batch 16) | 344.269 / 349.667 / 346.515 | 447.201 / 419.639 / 434.805 | 250.835 / 264.399 / 260.983 | 283.650 / 299.027 / 302.709 |
| Cross-encoder selected (25 × batch 16) | 230.488 / 222.534 / 213.060 | 364.900 / 333.332 / 283.032 | 139.285 / 139.715 / 138.722 | 163.897 / 162.616 / 159.416 |

### Per-query nDCG wins / losses / ties

| Run | vs BM25 | vs RRF |
| --- | ---: | ---: |
| BM25 | 0 / 0 / 300 | 34 / 65 / 201 |
| MiniLM + FAISS | 70 / 71 / 159 | 41 / 82 / 177 |
| BM25 + MiniLM + RRF | 65 / 34 / 201 | 0 / 0 / 300 |
| Cross-encoder reference (50 × batch 1) | 70 / 50 / 180 | 58 / 54 / 188 |
| Cross-encoder batching control (50 × batch 16) | 70 / 50 / 180 | 58 / 54 / 188 |
| Cross-encoder selected (25 × batch 16) | 65 / 49 / 186 | 53 / 53 / 194 |
