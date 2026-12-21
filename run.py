"""Command-line search and benchmark runner. No external packages needed for demo."""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from engine import BUILDERS, metrics


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def corpus(folder):
    return {str(row["_id"]): (row.get("title", "") + " " + row["text"]).strip()
            for row in load_jsonl(folder / "corpus.jsonl")}


def cases(folder, split):
    queries = {str(row["_id"]): row["text"] for row in load_jsonl(folder / "queries.jsonl")}
    labels = {}
    with (folder / "qrels" / (split + ".tsv")).open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                labels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return [(qid, queries[qid], labels[qid]) for qid in sorted(labels)]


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
    a = p.parse_args()
    if a.k < 1 or bool(a.eval) == bool(a.query and a.query.strip()):
        p.error("Use a positive k and either a nonempty query or --eval train/test")
    if a.out and not a.eval:
        p.error("--out requires --eval")
    docs = corpus(a.data)
    print(f"Loaded {len(docs)} documents. Building {a.mode} index...")
    search = BUILDERS[a.mode](docs)
    if a.eval:
        rows = evaluate(search, cases(a.data, a.eval), a.k)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    else:
        hits = search(a.query, a.k)
        for rank, doc_id in enumerate(hits, 1):
            print(f"{rank}. [{doc_id}] {docs[doc_id][:160]}")
        if not hits:
            print("No matching documents.")


if __name__ == "__main__":
    main()
