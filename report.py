"""Regenerate GitHub-ready comparison tables and the latency/quality plot."""
import argparse
import json
from io import StringIO
from pathlib import Path


LABELS = {
    "bm25": "BM25",
    "dense": "MiniLM + FAISS",
    "hybrid": "BM25 + MiniLM + RRF",
    "reference": "Cross-encoder reference",
    "batched": "Cross-encoder batching control",
    "selected": "Cross-encoder selected",
}


def label(run):
    name = LABELS[run["id"]]
    if run["mode"] == "rerank":
        name += f" ({run['depth']} × batch {run['batch']})"
    return name


def elapsed(value):
    return f"{value:.3f}"


def triples(passes, key, stage=None):
    return " / ".join(elapsed((record[stage] if stage else record)[key]) for record in passes)


def win_string(counts):
    return " / ".join(str(counts[kind]) for kind in ("wins", "losses", "ties"))


def tables(data):
    metrics, aliases = data["metrics"], data["aliases"]
    header = f"### Held-out SciFact results ({data['queries']} queries"
    header += ", partial run)\n\n" if data["partial"] else ")\n\n"
    rows = [
        "| Run | Recall@10 | nDCG@10 | Pool recall | Pipeline p50 (ms) | Pipeline p95 (ms) | Reranker p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    passes = [
        "| Run | Pipeline p50 (ms) | Pipeline p95 (ms) | Reranker p50 (ms) | Reranker p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    wins = [
        "| Run | vs BM25 | vs RRF |",
        "| --- | ---: | ---: |",
    ]
    for run in data["runs"]:
        name, primary = run["id"], aliases[run["id"]]
        stats = metrics[primary]
        rerank = stats.get("reranker")
        title = label(run)
        if primary != name:
            title += f" [reuses {primary}]"
        pool = f"{stats['pool_recall']:.4f}" if rerank else "—"
        model_p95 = elapsed(rerank["p95_ms"]) if rerank else "—"
        rows.append(f"| {title} | {stats['recall']:.4f} | {stats['ndcg']:.4f} | {pool} | "
                    f"{elapsed(stats['p50_ms'])} | {elapsed(stats['p95_ms'])} | {model_p95} |")
        if primary == name:
            records = stats["passes"]
            rerank_p50 = triples(records, "p50_ms", "reranker") if rerank else "—"
            rerank_p95 = triples(records, "p95_ms", "reranker") if rerank else "—"
            passes.append(f"| {title} | {triples(records, 'p50_ms')} | {triples(records, 'p95_ms')} | "
                          f"{rerank_p50} | {rerank_p95} |")
        wins.append(f"| {title} | {win_string(stats['vs_bm25'])} | {win_string(stats['vs_hybrid'])} |")
    return (header + "\n".join(rows) + "\n\n### Timing by pass\n\n" + "\n".join(passes)
            + "\n\n### Per-query nDCG wins / losses / ties\n\n" + "\n".join(wins) + "\n")


def plot(data, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "scifact",
                         "font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(9.5, 5), layout="constrained")
    palette = {"bm25": "#345577", "dense": "#087F8C", "hybrid": "#296941",
               "reference": "#8C4023", "batched": "#A26307", "selected": "#7135A3"}
    markers = {"bm25": "o", "dense": "s", "hybrid": "^", "reference": "D",
               "batched": "P", "selected": "*"}
    by_primary = {}
    for run in data["runs"]:
        by_primary.setdefault(data["aliases"][run["id"]], []).append(run)
    for primary, runs in by_primary.items():
        stats = data["metrics"][primary]
        names = [run["id"] for run in runs]
        title = label(runs[0])
        if len(names) > 1:
            title += " (also " + ", ".join(names[1:]) + ")"
        ax.scatter(stats["p95_ms"], stats["ndcg"], color=palette[primary], marker=markers[primary],
                   s=100, label=title, zorder=3)
    ax.set_xscale("log")
    ax.set(xlabel="Median pipeline p95 across timing passes (ms, log scale)", ylabel="Macro nDCG@10")
    ax.grid(alpha=0.27, which="major")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2, frameon=False)
    fig.suptitle(f"SciFact retrieval quality and latency · {data['queries']} test queries",
                 fontsize=15, fontweight="bold")
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None, "Creator": "benchmark report"})
    target.write_text("\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n",
                      encoding="utf-8")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    data = json.loads((args.results / "test_summary.json").read_text(encoding="utf-8"))
    (args.results / "comparison.md").write_text(tables(data), encoding="utf-8")
    plot(data, args.results / "quality-latency.svg")


if __name__ == "__main__":
    main()
