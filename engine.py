"""Implement the four checkpoints here. Run python -m unittest -v as you go."""
import re


def tokens(text):
    return re.findall(r"\w+", text.lower())


def top_ids(ids, scores, k):
    """Sort by descending score, then ascending string ID. Keep at most k."""
    if len(ids) != len(scores):
        raise ValueError("Each document needs one score.")
    ranked = sorted(zip(ids, scores), key=lambda pair: (-float(pair[1]), pair[0]))
    return [doc_id for doc_id, _ in ranked[:k]]


def build_overlap(docs):
    """Working example. Pay the indexing cost once, then return a search function."""
    index = {key: set(tokens(value)) for key, value in docs.items()}

    def search(query, k=10):
        wanted = set(tokens(query))
        counts = {key: len(wanted & words) for key, words in index.items()}
        matches = [key for key in counts if counts[key] > 0]
        return top_ids(matches, [counts[key] for key in matches], k)

    return search


def build_bm25(docs):
    # TODO 1. Import BM25Okapi here. Keep the same order for IDs and texts.
    # Build the index once. Return a function search(query, k=10) like the one above.
    # Ignore documents with no shared token. An empty query should return [].
    raise NotImplementedError("Start with checkpoint 1 in SPEC.md")


def build_dense(docs):
    # TODO 2. Import SentenceTransformer here, embed the corpus once per build.
    # Return a function search(query, k=10) that ranks by cosine similarity.
    raise NotImplementedError("See checkpoint 2")


def fuse(left, right, k=10, constant=60):
    # TODO 3. Two ordered lists of string IDs in, one ordered list out.
    raise NotImplementedError("See checkpoint 3")


def build_hybrid(docs):
    lexical, dense = build_bm25(docs), build_dense(docs)

    def search(query, k=10):
        return fuse(lexical(query, 100), dense(query, 100), k)

    return search


def metrics(ranking, relevant, k=10):
    # TODO 4. Return (recall_at_k, ndcg_at_k). The second argument is a set of IDs.
    raise NotImplementedError("See checkpoint 4")


BUILDERS = {"overlap": build_overlap, "bm25": build_bm25,
            "dense": build_dense, "hybrid": build_hybrid}
