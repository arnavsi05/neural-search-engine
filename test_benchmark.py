"""Check the evaluation protocol without loading a model or SciFact."""
import unittest

from benchmark import comparisons, percentile, percent_change, summarize, wins


class BenchmarkTests(unittest.TestCase):
    def test_nearest_rank_and_paired_wins(self):
        self.assertEqual(percentile(list(range(1, 21)), 0.95), 19)
        baseline = {"10": {"ndcg": 0.1}, "2": {"ndcg": 0.7}, "3": {"ndcg": 0.5}}
        rows = {"10": {"ndcg": 0.2}, "2": {"ndcg": 0.6}, "3": {"ndcg": 0.5}}
        self.assertEqual(wins(rows, baseline), {"wins": 1, "losses": 1, "ties": 1})
        self.assertIsNone(percent_change(1, 0))
        self.assertAlmostEqual(percent_change(0.6, 0.5), 20)
        self.assertEqual(percent_change(3, 8, reduction=True), 62.5)

    def test_repeat_latency_and_fixed_quality(self):
        first = {"1": {"ms": 3, "ndcg": 0.5, "recall": 1}}
        second = {"1": {"ms": 2, "ndcg": 1, "recall": 1}}
        third = {"1": {"ms": 6, "ndcg": 0, "recall": 0}}
        result = summarize([first, second, third])
        self.assertEqual(result["p95_ms"], 3)
        self.assertEqual(result["ndcg"], 0.5)
        self.assertEqual(len(result["passes"]), 3)

    def test_matched_reference(self):
        protocol = {"reference_depth": 50, "reference_batch": 1}
        runs = comparisons(protocol, {"depth": 25, "batch": 16})
        self.assertEqual([(run["depth"], run["batch"]) for run in runs[3:]],
                         [(50, 1), (50, 16), (25, 16)])
