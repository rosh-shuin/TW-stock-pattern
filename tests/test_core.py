import math
import unittest

import numpy as np

from twpv import settings
from twpv.labels import barrier_labels
from twpv.literals import info, literal_ids
from twpv.stats import benjamini_hochberg, clustered_batch, two_way, wilson


class LabelTests(unittest.TestCase):
    def setUp(self):
        T, S = 200, 4
        steps = np.zeros((T, S))
        steps[:, 0] = 0.01
        steps[:, 1] = -0.01
        steps[:, 3] = 0.01
        self.P = np.cumsum(steps, axis=0)
        self.seg = np.zeros((T, S), dtype=np.int32)
        self.seg[60:, 3] = 1
        self.sigma = np.full((T, S), 0.01, dtype=np.float32)
        self.start = np.ones((T, S), dtype=bool)

    def test_entry_barriers(self):
        y = barrier_labels(self.P, self.seg, self.sigma, self.start, 2.0, 1.0, 120, True)
        self.assertEqual(y[0, 0], 1.0)
        self.assertEqual(y[0, 1], 0.0)
        self.assertEqual(y[0, 2], 0.0)
        self.assertTrue(np.isnan(y[150, 2]))
        self.assertTrue(np.isnan(y[55, 3]))
        self.assertEqual(y[10, 3], 1.0)

    def test_exit_barriers(self):
        y = barrier_labels(self.P, self.seg, self.sigma, self.start, 0.5, 1.0, 60, False)
        self.assertEqual(y[0, 1], 1.0)
        self.assertEqual(y[0, 0], 0.0)
        self.assertEqual(y[0, 2], 0.0)


class StatsTests(unittest.TestCase):
    def test_bh(self):
        p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]
        self.assertEqual(list(benjamini_hochberg(p, 0.05)), [True, True] + [False] * 6)

    def test_wilson(self):
        lo, hi = wilson(5, 10)
        self.assertAlmostEqual(lo + hi, 1.0, places=6)
        self.assertAlmostEqual(lo, 0.2366, places=3)

    def test_two_way_matches_iid(self):
        rng = np.random.default_rng(1)
        y = (rng.random(4000) < 0.6).astype(float)
        stats = two_way(y, np.full(4000, 0.5), np.arange(4000), np.arange(4000))
        self.assertAlmostEqual(stats["se_p"], math.sqrt(stats["p"] * (1 - stats["p"]) / 4000), places=3)

    def test_cluster_inflation(self):
        c = np.array([[100, 100, 100, 100]])
        w = np.array([[90, 10, 90, 10]])
        b = np.array([0.5, 0.5, 0.5, 0.5])
        out = clustered_batch(c, w, b, 1.96)
        self.assertAlmostEqual(out["p"][0], 0.5)
        self.assertGreater(out["se_p"][0], math.sqrt(0.25 / 400) * 5)


class LiteralTests(unittest.TestCase):
    def test_literal_language(self):
        entry, exit_ = literal_ids("entry"), literal_ids("exit")
        self.assertEqual(len(entry), len(set(entry)))
        self.assertEqual(len(entry), 948)
        self.assertEqual(len(exit_), 235)
        self.assertTrue(all(info(lid)["span"] <= settings.ENTRY_SPAN[1] for lid in entry))
        self.assertTrue(all(info(lid)["span"] <= settings.EXIT_SPAN[1] for lid in exit_))
        self.assertEqual(info("vr@2>=1")["label"], "D-2 成交量/前20日均量 ≥ 2.72 倍")


if __name__ == "__main__":
    unittest.main()
