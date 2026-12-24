"""Reusable retrieval builders and relevance metrics."""
import math
import re
import time
from dataclasses import dataclass, field


def tokens(text):
    return re.findall(r"\w+", text.lower())


def positive_int(value, name="k"):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def top_ids(ids, scores, k):
    """Sort by descending score, then ascending string ID. Keep at most k."""
    positive_int(k)
    if len(ids) != len(scores):
        raise ValueError("Each document needs one score.")
    ranked = sorted(zip(ids, scores), key=lambda pair: (-float(pair[1]), pair[0]))
    return [doc_id for doc_id, _ in ranked[:k]]


def id_search(score):
    def search(query, k=10):
        return [doc_id for doc_id, _ in score(query, k)]

    return search


def ranked_scores(pairs, k):
    return sorted(pairs, key=lambda item: (-float(item[1]), item[0]))[:k]


def overlap_scores(docs):
    """Working example. Pay the indexing cost once, then return a search function."""
    index = {key: set(tokens(value)) for key, value in docs.items()}

    def search(query, k=10):
        positive_int(k)
        wanted = set(tokens(query))
        counts = {key: len(wanted & words) for key, words in index.items()}
        matches = [key for key in counts if counts[key] > 0]
        return ranked_scores(((key, counts[key]) for key in matches), k)

    return search


def build_overlap(docs):
    return id_search(overlap_scores(docs))


def bm25_scores(docs):
    from rank_bm25 import BM25Okapi

    ids = list(docs)
    documents = [tokens(docs[doc_id]) for doc_id in ids]
    postings = {}
    for row, words in enumerate(documents):
        for word in set(words):
            postings.setdefault(word, set()).add(row)
    index = BM25Okapi(documents) if postings else None

    def search(query, k=10):
        positive_int(k)
        words = tokens(query)
        rows = set()
        for word in words:
            rows.update(postings.get(word, ()))
        if not rows:
            return []
        rows = list(rows)
        scores = index.get_batch_scores(words, rows)
        return ranked_scores(((ids[row], float(score))
                              for row, score in zip(rows, scores)), k)

    return search


def build_bm25(docs):
    return id_search(bm25_scores(docs))


def dense_scores(docs, *, backend="faiss", device="cpu", folder=None):
    from dataio import SCIFACT
    from index_store import ExactIndex, load_index
    from models import embed, load_encoder

    index, manifest = None, None
    if docs:
        if folder is not None and (folder.name == SCIFACT.name or (folder / "index").exists()):
            index, manifest = load_index(folder / "index", docs)
        model = load_encoder(device)
        if index is None:
            index = ExactIndex(docs, embed(model, list(docs.values())), backend=backend)

    def score(query, k=10):
        positive_int(k)
        if index is None or not query.strip():
            return []
        return index.score(embed(model, [query])[0], k)

    return score, manifest


def build_dense(docs, *, backend="faiss"):
    score, _ = dense_scores(docs, backend=backend)
    return id_search(score)


def first_ranks(ids):
    ranks = {}
    for rank, doc_id in enumerate(ids, 1):
        ranks.setdefault(doc_id, rank)
    return ranks


def rrf_scores(*rankings, constant=60):
    if type(constant) is not int or constant < 0:
        raise ValueError("constant must be a nonnegative integer")
    scores = {}
    for ranking in rankings:
        for doc_id, rank in first_ranks(ranking).items():
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (constant + rank)
    return scores


def fuse(left, right, k=10, constant=60):
    scores = rrf_scores(left, right, constant=constant)
    return top_ids(scores.keys(), scores.values(), k)


CANDIDATES = 100
RRF_CONSTANT = 60
MODES = ("overlap", "bm25", "dense", "hybrid", "rerank")
SCORE_MEANINGS = {
    "overlap": "shared unique token count",
    "bm25": "BM25Okapi score",
    "dense": "cosine similarity",
    "hybrid": "reciprocal rank fusion score",
    "rerank": "cross-encoder logit",
}


@dataclass
class Ranking:
    hits: list
    pool: list = field(default_factory=list)
    components: dict = field(default_factory=dict)
    reranker_ms: float | None = None

    @property
    def ids(self):
        return [doc_id for doc_id, _ in self.hits]


class SearchEngine:
    def __init__(self, docs, modes=MODES, *, device="cpu", folder=None):
        self.docs, self.modes, self.device = docs, tuple(modes), device
        self.scorers = {}
        self.manifest = None
        self.reranker = None
        if set(self.modes) - set(MODES):
            raise ValueError("Unknown search mode")
        if "overlap" in self.modes:
            self.scorers["overlap"] = overlap_scores(docs)
        if set(self.modes) & {"bm25", "hybrid", "rerank"}:
            self.scorers["bm25"] = bm25_scores(docs)
        if set(self.modes) & {"dense", "hybrid", "rerank"}:
            self.scorers["dense"], self.manifest = dense_scores(docs, device=device, folder=folder)
        if "rerank" in self.modes:
            from models import load_reranker

            self.reranker = load_reranker(device)

    def rank(self, query, mode, k=10, *, depth=25, batch=8, explain=False, profile=False):
        positive_int(k)
        if mode not in self.modes:
            raise ValueError(f"Mode unavailable: {mode}")
        query = query.strip()
        if not query:
            return Ranking([])
        if mode == "rerank":
            positive_int(depth, "depth")
            positive_int(batch, "batch")
        lexical, dense, fused, reranked = [], [], {}, {}
        pool, reranker_ms = [], None
        if mode in self.scorers:
            hits = self.scorers[mode](query, k)
            if mode == "bm25":
                lexical = [doc_id for doc_id, _ in hits]
            if mode == "dense":
                dense = [doc_id for doc_id, _ in hits]
        else:
            lexical = [doc_id for doc_id, _ in self.scorers["bm25"](query, CANDIDATES)]
            dense = [doc_id for doc_id, _ in self.scorers["dense"](query, CANDIDATES)]
            fused = rrf_scores(lexical, dense, constant=RRF_CONSTANT)
            hits = ranked_scores(fused.items(), max(depth, k) if mode == "rerank" else k)
            if mode == "rerank" and hits:
                pool = [doc_id for doc_id, _ in hits]
                scores, reranker_ms = self._rerank(query, pool, batch, profile)
                reranked = dict(zip(pool, scores))
                hits = ranked_scores(reranked.items(), k)
        components = {}
        if explain:
            bm25_ranks, dense_ranks = first_ranks(lexical), first_ranks(dense)
            components = {
                doc_id: {"bm25_rank": bm25_ranks.get(doc_id), "dense_rank": dense_ranks.get(doc_id),
                         "rrf_score": fused.get(doc_id), "reranker_score": reranked.get(doc_id)}
                for doc_id, _ in hits
            }
        return Ranking(hits, pool, components, reranker_ms)

    def _rerank(self, query, pool, batch, profile):
        import torch
        from models import synchronize

        pairs = [(query, self.docs[doc_id]) for doc_id in pool]
        if profile:
            synchronize(self.device)
            start = time.perf_counter()
        with torch.inference_mode():
            scores = self.reranker.predict(
                pairs, batch_size=batch, show_progress_bar=False, convert_to_numpy=True,
                activation_fn=torch.nn.Identity(),
            )
        elapsed = None
        if profile:
            synchronize(self.device)
            elapsed = (time.perf_counter() - start) * 1000
        return [float(score) for score in scores], elapsed


def build_hybrid(docs):
    engine = SearchEngine(docs, ("hybrid",))

    def search(query, k=10):
        return engine.rank(query, "hybrid", k).ids

    return search


def build_rerank(docs):
    engine = SearchEngine(docs, ("rerank",))

    def search(query, k=10):
        return engine.rank(query, "rerank", k).ids

    return search


def metrics(ranking, relevant, k=10):
    positive_int(k)
    if not relevant:
        return 0.0, 0.0
    ranks = first_ranks(ranking[:k])
    hits = [rank for doc_id, rank in ranks.items() if doc_id in relevant]
    dcg = sum(1 / math.log2(rank + 1) for rank in hits)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return len(hits) / len(relevant), dcg / ideal


BUILDERS = {"overlap": build_overlap, "bm25": build_bm25,
            "dense": build_dense, "hybrid": build_hybrid, "rerank": build_rerank}
