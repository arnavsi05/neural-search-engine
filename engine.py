"""Reusable retrieval builders and relevance metrics."""
import re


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


def build_overlap(docs):
    """Working example. Pay the indexing cost once, then return a search function."""
    index = {key: set(tokens(value)) for key, value in docs.items()}

    def search(query, k=10):
        positive_int(k)
        wanted = set(tokens(query))
        counts = {key: len(wanted & words) for key, words in index.items()}
        matches = [key for key in counts if counts[key] > 0]
        return top_ids(matches, [counts[key] for key in matches], k)

    return search


def build_bm25(docs):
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
        return top_ids([ids[row] for row in rows], scores, k)

    return search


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
