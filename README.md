# Hybrid Search Engine

When does semantic retrieval find relevant papers that keyword search misses, and how much latency is that improvement worth?

In the synthetic demo, the query **bicycle routes** has no tokens in common with the paper titled **Bike lanes**. The pinned models produce the following output.

```console
$ python run.py bm25 "bicycle routes"
Loaded 5 documents. Building bm25 index...
No matching documents.

$ python run.py dense "bicycle routes" --k 3
Loaded 5 documents. Building dense index...
1. [a] Bike lanes Protected cycling paths keep cyclists away from traffic.
2. [d] Ocean currents Wind moves surface water across oceans.
3. [b] Energy storage Lithium batteries store electricity from solar panels.
```

On 300 held-out SciFact queries, dense top-10 found **38 judged query–paper pairs across 33 queries** that BM25 top-10 missed. BM25 found 28 pairs across 26 queries that dense missed. Dense alone scored 0.6451 nDCG@10, BM25 scored 0.6519, and fusion reached 0.6816.

For SciFact query **1088** about Bcl2 and tumor maintenance, the judged paper **37549932** was outside BM25's top ten, ranked first with dense retrieval, tenth after fusion, and first after reranking.

```mermaid
flowchart LR
    Q[Query] --> B[BM25 token matches]
    Q --> D[MiniLM embeddings + FAISS]
    B --> F[Reciprocal rank fusion]
    D --> F
    F --> C[MiniLM cross-encoder]
    F -->|hybrid| R[Ranked paper IDs]
    C -->|rerank| R
```

BM25 and FAISS each contribute up to 100 candidates. RRF gives papers credit from both ranked lists. The optional cross-encoder scores a prefix of the fused list using the query and each paper's title and abstract.

## SciFact results

| Run | Recall@10 | nDCG@10 | Pool recall | Pipeline p50 (ms) | Pipeline p95 (ms) | Reranker p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.7740 | 0.6519 | — | 46.979 | 91.332 | — |
| MiniLM + FAISS | 0.7833 | 0.6451 | — | 14.625 | 21.032 | — |
| BM25 + MiniLM + RRF | 0.8059 | 0.6816 | — | 65.025 | 113.375 | — |
| Cross-encoder reference (50 × batch 1) | 0.8272 | 0.6947 | 0.9397 | 674.779 | 939.064 | 819.734 |
| Cross-encoder batching control (50 × batch 16) | 0.8272 | 0.6947 | 0.9397 | 346.515 | 434.805 | 299.027 |
| Cross-encoder selected (25 × batch 16) | 0.8063 | 0.6847 | 0.8837 | 222.534 | 333.332 | 162.616 |

![SciFact macro nDCG@10 against median pipeline p95 on a log scale](results/quality-latency.svg)

**Use RRF as the default on this collection.** It gained 0.0298 nDCG@10 over BM25 for 22.0 ms more median pipeline p95. The selected reranker added 0.0031 nDCG@10 over RRF and cost another 220.0 ms at p95, with 53 wins and 53 losses. Depth 50 with batch 16 gave the highest measured quality at 434.8 ms pipeline p95. The first timing pass was substantially slower for several runs. Use the per-pass values when judging tail latency.

**Batching and depth.** At depth 50, changing batch size from 1 to 16 preserved the same top-10 rankings. Pipeline p95 fell from 939.1 to 434.8 ms (−504.3 ms), and reranker p95 fell from 819.7 to 299.0 ms (−520.7 ms). Reducing depth to 25 saved another 101.5 ms of pipeline p95 and cost 0.0100 nDCG@10 and 0.0209 Recall@10.

**Hypotheses.** The selected run moved BM25's nDCG@10 from 0.6519 to 0.6847 (+0.0328 absolute, +5.03% relative) and Recall@10 from 0.7740 to 0.8063 (+0.0323). Both fell short of the +12.1% nDCG and 0.92 recall hypotheses. Reranker p95 fell from 819.7 to 162.6 ms (−657.1 ms, −80.2%), exceeding the 40% hypothesis. Pipeline p95 fell from 939.1 to 333.3 ms (−605.7 ms, −64.5%).

[Per-pass percentiles and paired wins/losses/ties](results/comparison.md) · [Per-query IDs, judgments, hits and times](results/test_queries.json) · [Machine-readable run summary](results/test_summary.json)

### Experimental protocol

The fixed training subset consists of 12 of 809 judged train queries, sampled with seed 2601. The sweep logs nine depth × batch settings to local MLflow. It selects the lowest pipeline p95 within 0.005 absolute nDCG@10 of the best training setting, using smaller depth and then smaller batch to break ties. [Training sweep](results/train_summary.json) · [Frozen configuration](config/scifact.json)

Each timing pass ran the same 300 held-out queries in ascending string ID order, with concurrency 1 and ten warm-up queries from the training split before each configuration. Run order alternated forward, reverse, forward. Macro Recall@10 and nDCG@10 use the first pass and binary labels. Latency columns show the median of three nearest-rank percentiles. Within a pass, p95 is the 285th of 300 sorted times. Pool recall measures the fraction of judged papers in the truncated RRF list sent to the cross-encoder. Wins, losses, and ties compare per-query nDCG@10.

Pipeline time starts before query tokenization and ends at ranked IDs, including fusion and reranking where used. CUDA is synchronized around the measurement. Reranker time covers pair tokenization, padded forward passes and transfer of the logits back to the host. Model and index loading, judgment scoring, artifact writes and MLflow are outside these timers. The API's elapsed field measures server-side retrieval. HTTP round-trip latency also includes request transfer, validation, scheduler and semaphore waiting, formatting and serialization.

Measured on Ubuntu 24.04.3 under WSL2 (kernel 6.6.87.2), with a Core i7-13620H, RTX 4070 Laptop GPU, CUDA 12.8 and two CPU inference threads. The environment used Python 3.12.3, PyTorch 2.7.1+cu128, Sentence Transformers 4.1.0, Transformers 4.51.3, NumPy 2.2.6 and FAISS CPU 1.11.0. [Full environment and revisions](results/test_summary.json)

With the encoder already loaded, the SciFact index build took **11.68 s** and produced **8,022,062 bytes** across the FAISS file, ID map and manifest. FAISS retrieval ran on CPU in every comparison. [Index build record](results/index_build.json)

### Where the rankings changed

- **Keyword win, query 1024.** The claim mentions recurrent mutations at CTCF anchor sites. Judged paper `5373138` has the terms *CTCF*, *anchor* and *mutations* in its abstract. BM25 ranked it first. Dense put it outside the top ten, RRF moved it to sixth, and the selected cross-encoder returned it to first.
- **Semantic win, query 1088.** Judged paper `37549932`, *Antiapoptotic BCL-2 is required for maintenance of a model leukemia*, uses *BCL-2* and *leukemia* where the query uses *Bcl2* and *tumors*. Dense ranked it first. BM25 left it outside its first 100, so its RRF score came entirely from dense rank 1 (1/61). Fusion placed it tenth and a cross-encoder logit of 4.318 brought it back to first.
- **Candidate cutoff failure, query 1049.** The claim concerns cell and tissue specificity in ribosomopathies. Judged paper `12486491`, *Ribosome-Mediated Specificity in Hox mRNA Translation and Vertebrate Tissue Patterning*, was outside the top ten of both retrievers and RRF. It missed the depth-25 pool. The depth-50 run included it and moved it to fourth.

SciFact provides incomplete judgments on a small collection. Unjudged papers score as nonrelevant. Title plus abstract may omit useful full-text evidence. MiniLM encodes at most 256 WordPiece tokens including special tokens, truncating at the end. The cross-encoder allows a 512-token pair and trims the longer input first. Its MS MARCO training domain differs from scientific claims. These are single-machine timings. A paper's relevance does not establish whether a scientific claim is true.

## Run on Ubuntu or WSL

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run each command from the repository root. Model downloads are public and revision-pinned. No API key is required.

```sh
uv venv --python 3.12 .venv
```

```sh
source .venv/bin/activate
```

Install the CPU PyTorch wheel, or use the second command for the CUDA 12.8 wheel used in the benchmark. CUDA needs a compatible NVIDIA driver.

```sh
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
```

```sh
uv pip install --index https://download.pytorch.org/whl/cu128 'torch==2.7.1+cu128'
```

```sh
uv pip install -r requirements.txt
```

```sh
python run.py overlap "solar batteries"
```

```sh
python run.py overlap --eval train
```

The unchanged starter example returns **b** for “solar batteries” and exactly **0.75** for both relevance means. The original checkout had three passes and four skipped checkpoints. The finished full suite runs all seven original tests.

```sh
python dataio.py download-scifact
```

The downloader verifies BEIR's catalog MD5 before extracting the four required files and checking IDs, qrels, and split counts. The index stores an ordered row-to-ID map and a manifest bound to the corpus fingerprint, text preparation, model revision, normalization and dimension. Exact FAISS inner product equals cosine similarity for the normalized 384-dimensional float32 vectors. At 5,183 vectors this fits in memory and makes approximate search unnecessary. Rebuild with the index command if the corpus or manifest changes.

```sh
python index_store.py --device cuda --out results/work/index_build.json
```

Use `--device cpu` for indexing and benchmarking on CPU. Search and serving default to CPU. Replace the query below with any text or use the case studies' query texts.

```sh
python run.py rerank "bicycle routes" --k 3 --explain
```

### API

Start the synthetic demo in one terminal. Visit [interactive docs](http://127.0.0.1:8000/docs).

```sh
uvicorn api:app
```

Start SciFact after building its index. Set `SEARCH_MODES=bm25` for a keyword-only worker. The default permits one in-flight retrieval per worker.

```sh
SEARCH_DATA=data/scifact SEARCH_DEVICE=cuda uvicorn api:app
```

```sh
curl --fail-with-body http://127.0.0.1:8000/health
```

```sh
curl --fail-with-body http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Silencing of Bcl2 is important for the maintenance and progression of tumors.","mode":"rerank","k":1,"explain":true}'
```

[Captured SciFact response for query 1088](results/api_response.json)

Use `"explain":true` to include BM25 rank, dense rank, RRF score and cross-encoder score. Missing values are JSON `null`. A cross-encoder score is a logit. A dense score is cosine similarity. A hybrid score is the sum of reciprocal ranks with constant 60. Read these values as ranking scores on their original scales.

### Tests and measurement

A lightweight test environment needs only `uv pip install -r requirements-offline.txt`. The offline suite exercises deterministic neural fixtures, index integrity and ties, HTTP validation, model reuse, and the metrics cross-check.

```sh
python -m unittest -v test_offline test_benchmark test_engine.DemoTests test_engine.KeywordTests test_engine.FusionTests test_engine.MetricTests
```

Run the model-enabled suite with the full requirements. For repeat offline runs after the first model downloads, set `HF_HUB_OFFLINE=1`.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m unittest -v
```

To reproduce the training sweep separately, write its selection to an ignored path. Reproduce the held-out comparison with the committed recipe. Each completed run within a pass is checkpointed. Reissue the same command to resume on the same source revision, device, data and environment.

```sh
python benchmark.py sweep --device cuda --out results/work/repro --freeze results/work/repro/scifact.json
```

```sh
python benchmark.py test --device cuda --out results/work/repro
```

```sh
python report.py --results results/work/repro
```

```sh
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1
```

The tracking UI listens on [localhost port 5000](http://127.0.0.1:5000). Test and training experiments store parameters, metrics and compact JSON artifacts locally.

## Credits

Built from the four-checkpoint [starter](SPEC.md). Corpus and judgments come from [SciFact](https://github.com/allenai/scifact) via [BEIR](https://github.com/beir-cellar/beir/wiki/Datasets-available). The pretrained models are [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). The implementation uses [rank_bm25](https://github.com/dorianbrown/rank_bm25), [Sentence Transformers](https://www.sbert.net/), [PyTorch](https://pytorch.org/), [FAISS](https://github.com/facebookresearch/faiss), [FastAPI](https://fastapi.tiangolo.com/) and [MLflow](https://mlflow.org/).
