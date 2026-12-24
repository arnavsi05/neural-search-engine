"""Command-line search and single-pass evaluation."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path
from dataio import cases, corpus, load_jsonl, scifact_cases
from engine import BUILDERS, SearchEngine, metrics
from index_store import IndexUnavailable
from models import configure_threads
from settings import rerank_settings


def evaluate(search, examples, k):
    if not examples:
        raise ValueError("No labeled queries found")
    search(examples[0][1], k)  # warm-up, excluded from measurements
    rows = []
    for qid, query, relevant in examples:
        start = time.perf_counter()
        hits = search(query, k)
        elapsed = 1000 * (time.perf_counter() - start)
        if len(hits) > k or len(hits) != len(set(hits)):
            raise ValueError("Invalid result list for query " + qid)
        recall, ndcg = metrics(hits, relevant, k)
        rows.append(dict(id=qid, recall=recall, ndcg=ndcg, ms=elapsed, hits=hits))
    times = sorted(row["ms"] for row in rows)
    print(f"queries={len(rows)}  Recall@{k}={statistics.mean(r['recall'] for r in rows):.4f}"
          f"  nDCG@{k}={statistics.mean(r['ndcg'] for r in rows):.4f}"
          f"  p95={times[math.ceil(.95 * len(times)) - 1]:.2f} ms")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=BUILDERS)
    p.add_argument("query", nargs="?")
    p.add_argument("--data", type=Path, default=Path("data/demo"))
    p.add_argument("--eval", choices=["train", "test"])
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--depth", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--explain", action="store_true")
    a = p.parse_args()
    if a.k < 1 or bool(a.eval) == bool(a.query and a.query.strip()):
        p.error("Use a positive k and either a nonempty query or --eval train/test")
    if a.out and not a.eval:
        p.error("--out requires --eval")
    if min(value for value in (a.threads, a.depth, a.batch) if value is not None) < 1:
        p.error("threads, depth and batch must be positive")
    try:
        docs = corpus(a.data)
        if a.mode in ("dense", "hybrid", "rerank"):
            configure_threads(a.threads)
        print(f"Loaded {len(docs)} documents. Building {a.mode} index...")
        engine = SearchEngine(docs, (a.mode,), device=a.device, folder=a.data)
    except (OSError, IndexUnavailable, ValueError) as error:
        p.exit(1, f"{error}\n")
    settings = rerank_settings(a.data, a.depth, a.batch)
    if a.eval:
        examples = (scifact_cases(a.data, a.eval, docs) if a.data.name == "scifact"
                    else cases(a.data, a.eval, docs))
        rows = evaluate(lambda query, k: engine.rank(query, a.mode, k, **settings).ids,
                        examples, a.k)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    else:
        result = engine.rank(a.query, a.mode, a.k, explain=a.explain, **settings)
        for rank, (doc_id, _) in enumerate(result.hits, 1):
            print(f"{rank}. [{doc_id}] {docs[doc_id][:160]}")
            if a.explain:
                print("   " + json.dumps(result.components[doc_id]))
        if not result.hits:
            print("No matching documents.")


if __name__ == "__main__":
    main()
