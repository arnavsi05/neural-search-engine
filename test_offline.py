"""Deterministic integration checks. Neural calls here use explicit fixtures."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

from api import create_app
from dataio import cases, corpus
from engine import SearchEngine
from index_store import ExactIndex, IndexUnavailable, load_index, save_index

DEMO = Path("data/demo")


class IndexTests(unittest.TestCase):
    def test_oracle_ties_and_reload(self):
        docs = {"z": "zero", "a": "one", "b": "two", "c": "three"}
        vectors = np.zeros((4, 384), dtype=np.float32)
        vectors[:3, 0] = 1
        vectors[3, :2] = [0.6, 0.8]
        reference = ExactIndex(docs, vectors, backend="numpy")
        faiss = ExactIndex(docs, vectors)
        with tempfile.TemporaryDirectory() as staging:
            target = Path(staging) / "index"
            manifest = save_index(target, docs, faiss)
            restored, actual = load_index(target, docs)
            self.assertEqual(actual, manifest)
            self.assertEqual(restored.score(vectors[0], 2), [("a", 1), ("b", 1)])
            for vector in vectors:
                for k in (1, 2, 3, 10):
                    expected_ids, expected_scores = zip(*reference.score(vector, k))
                    for index in (faiss, restored):
                        ids, scores = zip(*index.score(vector, k))
                        self.assertEqual(ids, expected_ids)
                        np.testing.assert_allclose(scores, expected_scores, atol=1e-6)
            with self.assertRaisesRegex(IndexUnavailable, "manifest differs"):
                load_index(target, dict(reversed(list(docs.items()))))
            target.joinpath("ids.json").write_text('["b"]', encoding="utf-8")
            with self.assertRaisesRegex(IndexUnavailable, "checksum mismatch"):
                load_index(target, docs)

    def test_qrels_split_and_references(self):
        with tempfile.TemporaryDirectory() as staging:
            folder = Path(staging)
            (folder / "qrels").mkdir()
            (folder / "queries.jsonl").write_text(
                '{"_id":"001","text":"claim"}\n{"_id":"002","text":"unlabeled"}\n',
                encoding="utf-8",
            )
            target = folder / "qrels/test.tsv"
            header = "query-id\tcorpus-id\tscore\n"
            target.write_text(header + "001\t09\t0\n", encoding="utf-8")
            self.assertEqual(cases(folder, "test", {"09"}), [("001", "claim", set())])
            with self.assertRaisesRegex(ValueError, "Invalid test judgment"):
                cases(folder, "test", {"9"})


class APITests(unittest.TestCase):
    def test_lexical_validation_and_cli_agreement(self):
        with patch("models.load_reranker") as reranker, patch("models.load_encoder") as encoder:
            with TestClient(create_app(modes=("overlap", "bm25"))) as client:
                health = client.get("/health").json()
                self.assertTrue(health["ready"])
                self.assertEqual(health["corpus_count"], 5)
                request = {"query": " water ", "mode": "bm25", "k": 3}
                result = client.post("/search", json=request)
                self.assertEqual(result.status_code, 200)
                hits = result.json()["hits"]
                self.assertEqual([hit["id"] for hit in hits], ["c", "d"])
                self.assertNotIn("components", hits[0])
                explained = client.post("/search", json=request | {"explain": True}).json()
                self.assertEqual(explained["hits"][0]["components"], {
                    "bm25_rank": 1, "dense_rank": None, "rrf_score": None, "reranker_score": None,
                })
                cli = subprocess.check_output([sys.executable, "run.py", "bm25", "water"], text=True)
                self.assertEqual([line.split("[")[1].split("]")[0] for line in cli.splitlines()
                                  if ". [" in line], [hit["id"] for hit in hits])
                for invalid in ({"k": 0}, {"k": 101}, {"k": True}, {"k": "1"}, {"k": 1.5},
                                {"query": " "}, {"query": "x" * 2049}, {"query": 3},
                                {"mode": "other"}):
                    self.assertEqual(client.post("/search", json=request | invalid).status_code, 422)
                self.assertEqual(client.post("/search", content="{").status_code, 422)
                self.assertEqual(client.post("/search", json=request | {"mode": "dense"}).status_code, 503)
            encoder.assert_not_called()
            reranker.assert_not_called()

    def test_missing_index(self):
        with tempfile.TemporaryDirectory() as staging:
            folder = Path(staging) / "scifact"
            folder.mkdir()
            (folder / "corpus.jsonl").write_bytes((DEMO / "corpus.jsonl").read_bytes())
            with patch("api.configure_threads"), patch("models.load_encoder") as encoder:
                with TestClient(create_app(folder, ("dense",))) as client:
                    self.assertEqual(client.get("/health").status_code, 503)
                    hit = client.post("/search", json={"query": "water", "mode": "dense"})
                    self.assertEqual(hit.status_code, 503)
                    self.assertIn("python index_store.py", hit.json()["detail"])
                encoder.assert_not_called()

    def test_reuse_modes_and_rerank_pool(self):
        dense = Mock(return_value=[("b", 0.8), ("a", 0.7), ("c", 0.5)])
        fake_rerank = Mock(return_value=([3.0, 3.0, -1.0], None))
        with (patch("api.configure_threads"), patch("engine.dense_scores", return_value=(dense, None)) as encoder,
              patch("models.load_reranker") as reranker, patch.object(SearchEngine, "_rerank", fake_rerank)):
            with TestClient(create_app()) as client:
                request = {"query": "bicycle routes", "mode": "rerank", "k": 3, "explain": True}
                for _ in range(2):
                    response = client.post("/search", json=request)
                    self.assertEqual(response.status_code, 200)
                    hits = response.json()["hits"]
                    self.assertEqual([hit["id"] for hit in hits], ["a", "b", "c"])
                    self.assertEqual(hits[0]["components"]["dense_rank"], 2)
                    self.assertIsNone(hits[0]["components"]["bm25_rank"])
                self.assertEqual(client.get("/health").json()["index"]["backend"], "faiss.IndexFlatIP")
                self.assertEqual(fake_rerank.call_count, 2)
                self.assertEqual(dense.call_count, 2)
            encoder.assert_called_once()
            reranker.assert_called_once()
            engine = SearchEngine(corpus(DEMO), ("rerank",))
            self.assertEqual(len(engine.rank("bicycle routes", "rerank", 3, depth=1).pool), 3)
