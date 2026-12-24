"""Train-only model selection and repeatable, resumable SciFact comparisons."""
import argparse
import importlib.metadata
import itertools
import json
import math
import os
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

from dataio import SCIFACT, corpus, scifact_cases
from engine import CANDIDATES, RRF_CONSTANT, SearchEngine, metrics
from models import (DENSE_MODEL, DENSE_REVISION, RERANK_MODEL, RERANK_REVISION,
                    configure_threads, synchronize)
from settings import CONFIG

PROTOCOL = CONFIG.with_name("protocol.json")
PACKAGES = ("torch", "numpy", "faiss-cpu", "rank-bm25", "transformers",
            "sentence-transformers", "mlflow", "tokenizers", "safetensors", "huggingface-hub")
PIPELINE_SCOPE = "Wall-clock query tokenization/encoding through ranked IDs, concurrency 1"
RERANK_SCOPE = "CrossEncoder.predict including pair tokenization, padded forward passes and output transfer"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(value, indent=None if compact else 2,
                                  separators=(",", ":") if compact else None) + "\n",
                       encoding="utf-8")
    staging.replace(path)


def percentile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def timings(values):
    return dict(p50_ms=percentile(values, 0.5), p95_ms=percentile(values, 0.95))


def comparisons(protocol, selected):
    baseline = [dict(id=mode, mode=mode) for mode in ("bm25", "dense", "hybrid")]
    depth, batch = protocol["reference_depth"], protocol["reference_batch"]
    return baseline + [
        dict(id="reference", mode="rerank", depth=depth, batch=batch),
        dict(id="batched", mode="rerank", depth=depth, batch=selected["batch"]),
        dict(id="selected", mode="rerank", depth=selected["depth"], batch=selected["batch"]),
    ]


def hardware(device, threads):
    import torch

    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    return {
        "python": platform.python_version(), "system": platform.system(),
        "kernel": platform.release(), "architecture": platform.machine(), "cpu": cpu,
        "logical_cpus": os.cpu_count(), "device": device, "threads": threads,
        "cuda_runtime": torch.version.cuda if device.startswith("cuda") else None,
        "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "dense_model": [DENSE_MODEL, DENSE_REVISION], "rerank_model": [RERANK_MODEL, RERANK_REVISION],
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def run_pass(engine, examples, run, protocol, warmups=None):
    options = {name: run[name] for name in ("depth", "batch") if name in run}
    mode, k = run["mode"], protocol["k"]
    warmups = examples if warmups is None else warmups
    for _, query, _ in warmups[:protocol["warmup_queries"]]:
        engine.rank(query, mode, k, **options)
    rows = {}
    for qid, query, relevant in examples:
        synchronize(engine.device)
        start = time.perf_counter()
        ranking = engine.rank(query, mode, k, profile=True, **options)
        ids = ranking.ids
        synchronize(engine.device)
        elapsed = 1000 * (time.perf_counter() - start)
        recall, ndcg = metrics(ids, relevant, k)
        row = dict(hits=ids, recall=recall, ndcg=ndcg, ms=round(elapsed, 6))
        if mode == "rerank":
            row.update(reranker_ms=round(ranking.reranker_ms, 6), pool_size=len(ranking.pool),
                       pool_recall=len(set(ranking.pool) & relevant) / len(relevant) if relevant else 0,
                       pool_relevant=sorted(set(ranking.pool) & relevant))
        rows[qid] = row
    return rows


def score_pass(rows):
    items = list(rows.values())
    summary = {key: statistics.mean(row[key] for row in items) for key in ("recall", "ndcg")}
    summary.update(timings([row["ms"] for row in items]))
    if "reranker_ms" in items[0]:
        summary["reranker"] = timings([row["reranker_ms"] for row in items])
        summary["pool_recall"] = statistics.mean(row["pool_recall"] for row in items)
    return summary


def log_local(split, run, summary, protocol, environment, artifacts):
    import mlflow

    # The tracking files stay local and outside the evidence directory.
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment(f"scifact-{split}")
    with mlflow.start_run(run_name=run["id"]):
        mlflow.log_params(run | {"seed": protocol["seed"], "k": protocol["k"],
                                  "candidates": CANDIDATES, "rrf_constant": RRF_CONSTANT,
                                  "device": environment["device"], "threads": environment["threads"],
                                  "source_revision": environment["source_revision"],
                                  "warmup_queries": protocol["warmup_queries"],
                                  "queries": summary.get("queries", protocol["train_sample"]),
                                  "dense_revision": DENSE_REVISION, "rerank_revision": RERANK_REVISION})
        values = {key: value for key, value in summary.items() if type(value) in (int, float)}
        if "reranker" in summary:
            values.update({f"reranker_{key}": value for key, value in summary["reranker"].items()})
        mlflow.log_metrics(values)
        mlflow.log_dict(environment, "environment.json")
        mlflow.log_dict(protocol, "protocol.json")
        for path in artifacts:
            mlflow.log_artifact(str(path))


def sweep(args, engine, examples, protocol, environment):
    selected_cases = sorted(random.Random(protocol["seed"]).sample(examples, protocol["train_sample"]))
    runs = []
    for depth, batch in itertools.product(protocol["depths"], protocol["batches"]):
        run = dict(id=f"depth{depth}-batch{batch}", mode="rerank", depth=depth, batch=batch)
        path = args.out / "work" / f"train-{run['id']}.json"
        rows = checkpoint(path, environment, protocol, selected_cases, engine, run)
        result = run | score_pass(rows)
        log_local("train", run, result, protocol, environment, [path])
        runs.append(result)
        print(result, flush=True)
    best = max(run["ndcg"] for run in runs)
    winner = min((run for run in runs if run["ndcg"] >= best - protocol["ndcg_tolerance"]),
                 key=lambda run: (run["p95_ms"], run["depth"], run["batch"]))
    selected = {name: winner[name] for name in ("depth", "batch")}
    ids = [qid for qid, _, _ in selected_cases]
    write_json(args.out / "train_summary.json", {
        "split": "train", "queries": len(ids), "query_ids": ids, "runs": runs,
        "selected": selected, "protocol": protocol, "environment": environment,
    })
    if args.freeze:
        write_json(args.freeze, {"protocol": protocol, "selected": selected, "train_query_ids": ids,
                                 "train_device": environment["device"],
                                 "train_source_revision": environment["source_revision"]})


def checkpoint(path, environment, protocol, examples, engine, run, warmups=None):
    metadata = {"environment": environment, "protocol": protocol, "run": run,
                "corpus_sha256": engine.manifest["corpus_sha256"]}
    if path.exists():
        previous = read_json(path)
        if previous["metadata"] != metadata or list(previous["rows"]) != [row[0] for row in examples]:
            raise ValueError(f"Incompatible checkpoint {path}. Choose a fresh --out directory.")
        print(f"Reusing {path.name}", flush=True)
        return previous["rows"]
    rows = run_pass(engine, examples, run, protocol, warmups)
    write_json(path, {"metadata": metadata, "rows": rows}, compact=True)
    return rows


def wins(rows, baseline):
    deltas = [row["ndcg"] - baseline[qid]["ndcg"] for qid, row in rows.items()]
    return {"wins": sum(delta > 1e-12 for delta in deltas),
            "losses": sum(delta < -1e-12 for delta in deltas),
            "ties": sum(abs(delta) <= 1e-12 for delta in deltas)}


def percent_change(final, baseline, *, reduction=False):
    if not baseline:
        return None
    return 100 * (baseline - final if reduction else final - baseline) / baseline


def summarize(passes):
    summaries = [score_pass(rows) for rows in passes]
    result = dict(summaries[0])
    result["passes"] = summaries
    for key in ("p50_ms", "p95_ms"):
        result[key] = statistics.median(item[key] for item in summaries)
    if "reranker" in result:
        result["reranker"] = {key: statistics.median(item["reranker"][key] for item in summaries)
                              for key in ("p50_ms", "p95_ms")}
    return result


def evaluate_test(args, engine, examples, protocol, environment, frozen, warmups):
    runs = comparisons(protocol, frozen["selected"])
    unique, aliases = {}, {}
    for run in runs:
        signature = (run["mode"], run.get("depth"), run.get("batch"))
        primary = unique.setdefault(signature, run)
        aliases[run["id"]] = primary["id"]
    passes = {run["id"]: [] for run in unique.values()}
    order = list(unique.values())
    for index in range(protocol["test_passes"]):
        for run in order if index % 2 == 0 else reversed(order):
            name = run["id"]
            path = args.out / "work" / f"test-pass{index + 1}-{name}.json"
            rows = checkpoint(path, environment, protocol, examples, engine, run, warmups)
            passes[name].append(rows)
            print(f"Pass {index + 1} {name} n={len(rows)} {score_pass(rows)}", flush=True)
    report, query_rows = {}, {}
    for name, data in passes.items():
        row = summarize(data)
        row["queries"] = len(examples)
        row["vs_bm25"] = wins(data[0], passes["bm25"][0])
        row["vs_hybrid"] = wins(data[0], passes["hybrid"][0])
        row["ranking_changes_on_repeat"] = [sum(data[0][qid]["hits"] != run[qid]["hits"]
                                                for qid in data[0]) for run in data[1:]]
        report[name] = row
    for qid, _, relevant in examples:
        row = {"relevant": sorted(relevant), "runs": {}}
        for name, data in passes.items():
            record = dict(data[0][qid])
            record["ms"] = [item[qid]["ms"] for item in data]
            if "reranker_ms" in record:
                record["reranker_ms"] = [item[qid]["reranker_ms"] for item in data]
            row["runs"][name] = record
        query_rows[qid] = row
    final, bm25 = report[aliases["selected"]], report["bm25"]
    reference = report[aliases["reference"]]
    report_dir = args.out
    write_json(report_dir / "test_queries.json", query_rows, compact=True)
    summary = {
        "split": "test", "queries": len(examples), "partial": len(examples) != 300,
        "environment": environment, "config": frozen, "pipeline_scope": PIPELINE_SCOPE,
        "reranker_scope": RERANK_SCOPE, "index": engine.manifest, "runs": runs, "aliases": aliases,
        "metrics": report,
        "selected_vs_bm25": {"recall_delta": final["recall"] - bm25["recall"],
                             "ndcg_delta": final["ndcg"] - bm25["ndcg"],
                             "ndcg_gain_percent": percent_change(final["ndcg"], bm25["ndcg"])},
        "selected_vs_reference": {
            "pipeline_p95_reduction_percent": percent_change(final["p95_ms"], reference["p95_ms"],
                                                            reduction=True),
            "reranker_p95_reduction_percent": percent_change(final["reranker"]["p95_ms"],
                                                            reference["reranker"]["p95_ms"], reduction=True),
        },
    }
    write_json(report_dir / "test_summary.json", summary)
    for run in unique.values():
        log_local("test", run, report[run["id"]], protocol, environment,
                  [report_dir / "test_summary.json", report_dir / "test_queries.json"])
    print(f"Saved test evidence for {len(examples)} queries to {report_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sweep", "test"))
    parser.add_argument("--data", type=Path, default=SCIFACT)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Optional partial test run size")
    args = parser.parse_args()
    if args.limit is not None and (args.stage != "test" or not 1 <= args.limit <= 300):
        parser.error("--limit is for a test run and must be between 1 and 300")
    if args.freeze and args.stage != "sweep":
        parser.error("--freeze is for the training sweep")
    frozen = read_json(args.config) if args.stage == "test" else None
    protocol = frozen["protocol"] if frozen else read_json(PROTOCOL)
    if (protocol["candidates_per_retriever"], protocol["rrf_constant"]) != (CANDIDATES, RRF_CONSTANT):
        parser.error("Configured candidate settings differ from the shared retrieval engine")
    threads = protocol["threads"]
    configure_threads(threads)
    environment = hardware(args.device, threads)
    docs = corpus(args.data)
    train = scifact_cases(args.data, "train", docs)
    engine = SearchEngine(docs, ("bm25", "dense", "hybrid", "rerank"),
                          device=args.device, folder=args.data)
    if args.stage == "sweep":
        sweep(args, engine, train, protocol, environment)
    else:
        test = scifact_cases(args.data, "test", docs)
        evaluate_test(args, engine, test[:args.limit], protocol, environment, frozen, train)


if __name__ == "__main__":
    main()
