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


# Replace False with True on each decorator when you start that checkpoint.
@unittest.skipUnless(False, "Enable for checkpoint 1")
class KeywordTests(unittest.TestCase):
    def test_search(self):
        search = engine.build_bm25(DOCS)
        self.assertEqual(search("SOLAR batteries!", 1), ["b"])
        self.assertEqual(search("  "), [])
        self.assertEqual(search("xyzzy"), [])
        self.assertEqual(len(search("water", 1)), 1)


@unittest.skipUnless(False, "Enable for checkpoint 2")
class DenseTests(unittest.TestCase):
    def test_search(self):
        search = engine.build_dense(DOCS)
        result = search("solar batteries", 3)
        self.assertEqual(result[0], "b")
        self.assertEqual(len(set(result)), 3)
        self.assertEqual(result, search("solar batteries", 3))
        self.assertEqual(search(" "), [])


@unittest.skipUnless(False, "Enable for checkpoint 3")
class FusionTests(unittest.TestCase):
    def test_rrf(self):
        self.assertEqual(engine.fuse(["a","b"], ["c","b"]), ["b","a","c"])
        self.assertEqual(engine.fuse([], ["b","a"], 1), ["b"])
        self.assertEqual(engine.fuse([], []), [])


@unittest.skipUnless(False, "Enable for checkpoint 4")
class MetricTests(unittest.TestCase):
    def test_metrics(self):
        recall, gain = engine.metrics(["x","a"], {"a","b"}, 2)
        self.assertAlmostEqual(recall, 0.5)
        self.assertAlmostEqual(gain, 0.3868528072)
        self.assertEqual(engine.metrics([], {"a"}), (0,0))
        self.assertEqual(engine.metrics(["a","b"], {"a","b"}), (1,1))
        self.assertEqual(engine.metrics(["x","b"], {"b"}, 1), (0,0))
