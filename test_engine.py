import unittest
from pathlib import Path
import engine
from run import corpus, cases

DOCS = corpus(Path("data/demo"))


class DemoTests(unittest.TestCase):
    def test_loading(self):
        self.assertEqual(len(DOCS), 5)
        self.assertEqual(len(cases(Path("data/demo"), "train")), 4)

    def test_demo(self):
        search = engine.build_overlap(DOCS)
        self.assertEqual(search("Solar batteries!"), ["b"])
        self.assertEqual(search("bicycle routes"), [])

    def test_tie(self):
        self.assertEqual(engine.top_ids(["z","a"], [1,1], 2), ["a","z"])


class KeywordTests(unittest.TestCase):
    def test_search(self):
        search = engine.build_bm25(DOCS)
        self.assertEqual(search("SOLAR batteries!", 1), ["b"])
        self.assertEqual(search("  "), [])
        self.assertEqual(search("xyzzy"), [])
        self.assertEqual(len(search("water", 1)), 1)
        self.assertEqual(search("SOLAR batteries!", 50), ["b"])
        self.assertEqual(search("bicycle routes"), [])
        self.assertEqual(engine.build_bm25({"b": "water", "a": "water"})("water"),
                         ["a", "b"])
        self.assertEqual(engine.build_bm25({"a": "water", "b": "air"})("water"), ["a"])
        for limit in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                search("", limit)


class DenseTests(unittest.TestCase):
    def test_search(self):
        search = engine.build_dense(DOCS)
        result = search("solar batteries", 3)
        self.assertEqual(result[0], "b")
        self.assertEqual(len(set(result)), 3)
        self.assertEqual(result, search("solar batteries", 3))
        self.assertEqual(search(" "), [])
        self.assertEqual(search("bicycle routes", 1), ["a"])


class FusionTests(unittest.TestCase):
    def test_rrf(self):
        self.assertEqual(engine.fuse(["a","b"], ["c","b"]), ["b","a","c"])
        self.assertEqual(engine.fuse([], ["b","a"], 1), ["b"])
        self.assertEqual(engine.fuse([], []), [])
        self.assertEqual(engine.fuse(["a", "d", "b"], ["b", "a"], constant=1),
                         ["a", "b", "d"])
        self.assertEqual(engine.fuse(["z", "z", "z"], ["b", "a"]), ["b", "z", "a"])
        self.assertEqual(engine.fuse(["z"], ["a"]), ["a", "z"])


class MetricTests(unittest.TestCase):
    def test_metrics(self):
        recall, gain = engine.metrics(["x","a"], {"a","b"}, 2)
        self.assertAlmostEqual(recall, 0.5)
        self.assertAlmostEqual(gain, 0.3868528072)
        self.assertEqual(engine.metrics([], {"a"}), (0,0))
        self.assertEqual(engine.metrics(["a","b"], {"a","b"}), (1,1))
        self.assertEqual(engine.metrics(["x","b"], {"b"}, 1), (0,0))

    def test_duplicates_and_missing_labels(self):
        from math import log2

        recall, gain = engine.metrics(["a", "a", "b"], {"a", "b", "c"}, 3)
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertAlmostEqual(gain, 1.5 / (1.5 + 1 / log2(3)))
        self.assertEqual(engine.metrics(["a"], set()), (0, 0))

    def test_independent_ndcg(self):
        from sklearn.metrics import ndcg_score

        _, gain = engine.metrics(["x", "a", "b", "y"], {"a", "b"}, 3)
        self.assertAlmostEqual(gain, ndcg_score([[0, 1, 1, 0]], [[4, 3, 2, 1]], k=3))
