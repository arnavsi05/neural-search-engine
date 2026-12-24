"""Exact vector search and corpus-bound index artifacts."""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from dataio import TEXT_PREPARATION, corpus
from models import (DENSE_DIMENSION, DENSE_MAX_LENGTH, DENSE_MODEL, DENSE_REVISION,
                    configure_threads, embed, load_encoder, synchronize)


class IndexUnavailable(ValueError):
    pass


def fingerprint(docs):
    digest = hashlib.sha256()
    for item in docs.items():
        digest.update(json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def manifest_for(docs):
    return {
        "format": 1,
        "backend": "faiss.IndexFlatIP",
        "corpus_sha256": fingerprint(docs),
        "count": len(docs),
        "model": DENSE_MODEL,
        "model_revision": DENSE_REVISION,
        "max_length": DENSE_MAX_LENGTH,
        "text_preparation": TEXT_PREPARATION,
        "normalization": "L2",
        "dimension": DENSE_DIMENSION,
        "dtype": "float32",
    }


class ExactIndex:
    def __init__(self, ids, vectors=None, *, backend="faiss", native=None):
        import numpy as np

        self.ids = tuple(ids)
        self.backend = backend
        self.vectors = None
        self.native = None
        if backend == "numpy":
            self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        elif backend == "faiss":
            import faiss

            if native is None:
                vectors = np.ascontiguousarray(vectors, dtype=np.float32)
                native = faiss.IndexFlatIP(vectors.shape[1])
                native.add(vectors)
            self.native = native
        else:
            raise ValueError(f"Unknown dense backend: {backend}")

    def score(self, vector, k):
        import numpy as np

        k = min(k, len(self.ids))
        if not k:
            return []
        if self.backend == "numpy":
            pairs = zip(self.ids, self.vectors @ vector)
        else:
            query = np.ascontiguousarray(vector.reshape(1, -1), dtype=np.float32)
            count = min(k + 1, len(self.ids))
            scores, rows = self.native.search(query, count)
            # FAISS may omit ascending-ID ties at the cutoff. Expand only when needed.
            if count > k and scores[0, k - 1] == scores[0, k]:
                scores, rows = self.native.search(query, len(self.ids))
            pairs = ((self.ids[row], score) for row, score in zip(rows[0], scores[0])
                     if 0 <= row < len(self.ids))
        ranked = sorted(pairs, key=lambda item: (-item[1], item[0]))
        return [(doc_id, float(score)) for doc_id, score in ranked[:k]]


def save_index(folder, docs, index):
    import faiss

    if tuple(docs) != index.ids or index.native.d != DENSE_DIMENSION:
        raise ValueError("Index does not match corpus order or model dimension")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        root = Path(staging)
        manifest = manifest_for(docs)
        (root / "ids.json").write_text(json.dumps(index.ids) + "\n", encoding="utf-8")
        faiss.write_index(index.native, str(root / "dense.faiss"))
        for name in ("ids.json", "dense.faiss"):
            manifest[name + "_sha256"] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in ("dense.faiss", "ids.json", "manifest.json"):
            os.replace(root / name, folder / name)
    return manifest


def load_index(folder, docs):
    import faiss
    import numpy as np

    try:
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if not isinstance(manifest, dict) or any(
            manifest.get(key) != value for key, value in manifest_for(docs).items()
        ):
            raise ValueError("manifest differs from corpus or embedding settings")
        ids_blob = (folder / "ids.json").read_bytes()
        index_blob = (folder / "dense.faiss").read_bytes()
        for name, blob in (("ids.json", ids_blob), ("dense.faiss", index_blob)):
            if hashlib.sha256(blob).hexdigest() != manifest.get(name + "_sha256"):
                raise ValueError(f"{name} checksum mismatch")
        ids = json.loads(ids_blob)
        if ids != list(docs):
            raise ValueError("stored IDs differ from corpus row order")
        native = faiss.deserialize_index(np.frombuffer(index_blob, dtype=np.uint8))
        if (not isinstance(native, faiss.IndexFlatIP)
                or native.metric_type != faiss.METRIC_INNER_PRODUCT
                or native.d != DENSE_DIMENSION or native.ntotal != len(ids)):
            raise ValueError("unexpected FAISS index type, dimension or row count")
    except (OSError, ValueError, RuntimeError) as error:
        raise IndexUnavailable(
            f"Dense index unavailable ({error}). Rebuild with python index_store.py "
            f"--data {folder.parent}."
        ) from error
    return ExactIndex(ids, native=native), manifest


def build_index(folder, device, threads):
    docs = corpus(folder)
    configure_threads(threads)
    model = load_encoder(device)
    synchronize(device)
    start = time.perf_counter()
    index = ExactIndex(docs, embed(model, list(docs.values())))
    manifest = save_index(folder / "index", docs, index)
    synchronize(device)
    total = sum((folder / "index" / name).stat().st_size
                for name in ("dense.faiss", "ids.json", "manifest.json"))
    return {"seconds": time.perf_counter() - start, "bytes": total,
            "device": device, "threads": threads, "manifest": manifest}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the persistent exact SciFact index")
    parser.add_argument("--data", type=Path, default=Path("data/scifact"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    record = json.dumps(build_index(args.data, args.device, args.threads), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(record, encoding="utf-8")
    print(record, end="")
