import tempfile
import unittest
from pathlib import Path

import numpy as np

from twpv import library as lib
from twpv import report
from twpv.discover import discover_all
from twpv.grid import Grid
from twpv.live import update
from twpv.synthetic import synthetic_panel


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        panel, _ = synthetic_panel(n_stocks=160, n_days=800, seed=11)
        cls.grid = Grid(panel)
        cls.results = discover_all(cls.grid, with_null=True, log=lambda *_: None)

    def test_injected_pattern_found_and_null_clean(self):
        entry = self.results["entry"]
        self.assertGreater(len(entry["official"]), 0)
        self.assertEqual(entry["null"]["official"], 0)
        self.assertEqual(self.results["exit"]["null"]["official"], 0)
        top = entry["official"][0]
        self.assertGreater(top["holdout"]["p"], 0.5)
        self.assertGreater(top["holdout"]["p"], top["holdout"]["q"])

    def test_live_update_and_report(self):
        library = lib.merge({"patterns": [], "runs": []}, self.results, str(self.grid.dates[-1]))
        library, matches = update(self.grid, library)
        statuses = {p["status"] for p in library["patterns"]}
        self.assertTrue(statuses <= {"probation", "watch", "confirmed", "retired"})
        built = report.build(library, matches, self.grid, None)
        with tempfile.TemporaryDirectory() as tmp:
            text = report.write(built, Path(tmp) / "reports", Path(tmp) / "docs", Path(tmp) / "history")
            self.assertIn("進場型態", text)
            self.assertTrue((Path(tmp) / "docs" / "index.html").exists())
            self.assertTrue((Path(tmp) / "reports" / "latest.json").exists())
            self.assertEqual(len(list((Path(tmp) / "history").glob("*.json"))), 1)
        self.assertTrue(np.all([m["code"] for ms in matches.values() for m in ms]))


if __name__ == "__main__":
    unittest.main()
