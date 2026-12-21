# Build a hybrid search engine
**Winter break project · Python · Four checkpoints · About 10–16 focused hours**

**Question to answer** — When does a model that understands similarity find better documents than keyword matching, and how much extra time does it cost?

Build a command-line tool that takes a short search query and returns a ranked list of papers. Use a public benchmark to compare keyword search, embedding search and a combination of the two. The output is a list of sources. Leave generated answers, a UI, cloud services and fine-tuning for later.

## Start here · 15 minutes

Unzip the starter. Open the folder containing `run.py` in your editor, then open a terminal in that folder. Use Python 3.11 or 3.12. On Windows, use `py` if `python` is unavailable.

```sh
python run.py overlap "solar batteries"
python run.py overlap "bicycle routes"
python -m unittest -v
```

The first command returns document **b**. The second finds nothing, even though document **a** mentions bike lanes and cycling paths. This is the problem you will try to solve. Three starter tests should pass and four should be skipped. The demo data is made up for testing.

- **Read** `engine.py` first. Trace how `build_overlap` saves the index and returns a function that can answer many queries.
- **Edit** the four TODOs in `engine.py`. Enable one test class at a time in `test_engine.py` by changing its decorator from `False` to `True`. Run the tests after each change.
- **Provided** in `run.py` are the data loader, CLI, timing and report writer. You can leave them alone for your first pass.
- **Contract** for each search method — take a string and a positive result limit k, return at most k unique string IDs, best first. Break exact ties by ascending document ID. Return an empty list for blank input.

Create an isolated environment. Run the appropriate activation command for your computer.

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux
source .venv/bin/activate
```

If PowerShell blocks activation, use `.venv\Scripts\python.exe` instead of `python` for the rest of the commands. Install only the first dependency today.

## 1 · Keyword search with BM25 · 1–2 hours

```sh
python -m pip install rank-bm25
```

**Your first function** — `build_bm25(docs)`. The input is a dictionary of document IDs mapped to title plus text. BM25 rewards matches on unusual words and adjusts for document length. Use the library for the scoring math.

1. Import `BM25Okapi` from `rank_bm25` inside the function. Save a list of IDs and tokenize each document with the supplied `tokens()` helper in exactly that order.
2. Build one BM25 index over the list of token lists. Look at the [library example](https://github.com/dorianbrown/rank_bm25).
3. Define a nested `search(query, k=10)` like the overlap example. Tokenize the query the same way. Ask the index for scores with `get_scores`.
4. Exclude documents with no matching tokens. Keep the ID and score together when filtering. Call `top_ids` to order the candidates. Return the search function from the builder.

**Check** — Enable checkpoint 1 and run the tests. Then try these commands.

```sh
python run.py bm25 "solar batteries" --k 3
python run.py bm25 "bicycle routes"
```

Expect **b** first for the first query and no results for the second. Stop here on day one. You have a baseline to beat.

## 2 · Search by meaning · 2–4 hours

```sh
python -m pip install sentence-transformers
```

**Your function** — `build_dense(docs)`. An embedding is a vector of numbers representing the text. Similar vectors suggest related meanings even when the words differ.

1. Load [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) using `SentenceTransformer`. First use downloads the pretrained model. CPU is fine. No API key is needed.
2. Use `model.encode` on the ordered list of document strings with `normalize_embeddings=True` and `convert_to_numpy=True`. Do this once in the builder, outside the query function. Expect one row per document and 384 numbers per row.
3. Encode a query string the same way. Multiply the document matrix by the query vector using `@`. With normalized vectors, the resulting values are cosine similarities. Rank with `top_ids`.
4. Enable checkpoint 2. Run `python run.py dense "bicycle routes" --k 3`. Look for document **a** near the top. Inspect the text if the result surprises you.

**Watch out** — The model truncates long texts at 256 word pieces by default. Record this limitation. For a later experiment, compare title-only with title plus abstract. Never claim you trained this pretrained model.

## 3 · Combine the rankings · 1–2 hours

**Your function** — `fuse(left, right, k=10, constant=60)`. BM25 scores and cosine similarities use different scales. Combine their rank positions using [reciprocal rank fusion](https://www.elastic.co/guide/en/elasticsearch/reference/current/rrf.html).

- Start at rank 1 for each list. Add `1 / (60 + rank)` to each document's total whenever it appears. A missing document gets no points from that list.
- Use the function's `constant` parameter for 60. Sort once by total and keep the best k. The supplied hybrid builder retrieves 100 candidates per method before combining them.
- Example — for `[a, b]` and `[c, b]`, b gets `2/62`, while a and c get `1/61` each. The expected order is **b, a, c**.
- Enable checkpoint 3. Try `python run.py hybrid "bicycle routes" --k 3`. Add one test of your own for a document that appears in both lists at different ranks.

## 4 · Measure quality and speed · 3–5 hours

**Your function** — `metrics(ranking, relevant, k=10)`. A relevance judgment says which document is considered relevant to the query. Treat each positive label as relevant, and unjudged documents as nonrelevant for scoring. Use only the first k results.

- **Recall@k** measures how many known relevant papers you found. Divide the number of relevant hits by the total number of known relevant papers for this query.
- **nDCG@k** rewards placing the right papers early. For each relevant hit at position r starting at 1, add `1 / log2(r + 1)`. Divide that sum by the ideal sum you would get if all relevant hits came first, up to `min(k, len(relevant))`. Use `math.log2`.
- Return two zeros if there are no relevant labels. Enable checkpoint 4 and run `python -m unittest -v`. All seven original tests should now pass without skips.
- Run `python run.py overlap --eval train` on the demo. Both metrics should be **0.75** because the fourth query misses.

### Switch to real data

Download [SciFact from BEIR](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip). Extract the archive under `data/`. Check that `data/scifact/` directly contains `corpus.jsonl`, `queries.jsonl`, `qrels/train.tsv` and `qrels/test.tsv`. The [dataset catalog](https://ir-datasets.com/beir.html#beir/scifact/test) describes the 5,183 papers and 300 test queries. Here a query is a scientific claim and a hit is a paper relevant to evaluating it, whether or not it supports the claim.

1. Run `python run.py bm25 --data data/scifact --eval train`. Repeat with dense and hybrid. Use train labels to debug and select settings. You can evaluate without training a model.
2. Freeze your settings. Run the commands below with the same hardware, corpus text and result limit. The runner excludes initial loading and indexing, warms up once, and measures each query including query encoding. It rebuilds the index on each invocation, so allow extra time on CPU.
3. Report each method's mean quality scores and p95 latency, the time within which 95% of queries finished. Report your hardware. Do not tune settings on the test results.

```sh
python run.py bm25 --data data/scifact --eval test --out results/bm25.json
python run.py dense --data data/scifact --eval test --out results/dense.json
python run.py hybrid --data data/scifact --eval test --out results/hybrid.json
```

## Finish · 1–2 hours

Write a README with the problem, one example search, setup instructions, the table below and three case studies. Pick a query where keywords win, one where embeddings win and a failure. If a category never happens, say so. Use the query IDs in your JSON files to inspect hits and judgments. Report results even if BM25 wins.

| Method | Recall@10 | nDCG@10 | p95 ms |
|---|---:|---:|---:|
| BM25 | | | |
| MiniLM | | | |
| Hybrid | | | |

**Definition of done** — A reader can clone the repo, get the data, reproduce the table and understand why you would choose one method for a latency-sensitive application. Include a link to the [BEIR repository](https://github.com/beir-cellar/beir), credit the pretrained model and the provided starter, record dependency versions, and keep downloaded data and model files out of Git.

**If time is tight** — Finish BM25, dense and metrics first. A two-method report with measured results is a good stopping point. Add fusion next. After break, choose one extension such as persisting the embedding index, adding an API or fine-tuning on training labels. Benchmark the effect before writing a résumé bullet.
