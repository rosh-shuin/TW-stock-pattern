import unittest

from twpv import library as lib


def _item(pid, p):
    return {"id": pid, "kind": "entry", "literals": [pid], "text": pid, "span": 3,
            "train": {"n": 500, "p": p, "q": 0.4, "dates": 200, "lb_p": p - 0.05},
            "holdout": {"n": 200, "p": p, "q": 0.4, "dates": 90}}


def _results(official=(), watch=(), live_start="2026-01-02"):
    return {"entry": {"official": list(official), "watch": list(watch), "live_start": live_start}}


class LibraryTests(unittest.TestCase):
    def test_lifecycle(self):
        library = {"patterns": [], "runs": []}
        library = lib.merge(library, _results([_item("A", 0.62)], [_item("B", 0.55)], "2026-01-02"), "2026-06-01")
        entries = {e["id"]: e for e in library["patterns"]}
        self.assertEqual(entries["A"]["status"], "probation")
        self.assertEqual(entries["A"]["probation_until"], "2026-08-31")
        self.assertEqual(entries["B"]["status"], "watch")

        library = lib.merge(library, _results([_item("A", 0.70), _item("B", 0.66)], [], "2026-01-09"), "2026-06-08")
        entries = {e["id"]: e for e in library["patterns"]}
        self.assertEqual(entries["A"]["holdout"]["p"], 0.62)
        self.assertEqual(entries["A"]["latest"]["holdout"]["p"], 0.70)
        self.assertEqual(entries["A"]["live_start"], "2026-01-02")
        self.assertEqual(entries["B"]["status"], "probation")
        self.assertEqual(entries["B"]["holdout"]["p"], 0.66)
        self.assertEqual(entries["B"]["live_start"], "2026-01-09")

        entries["A"]["status"] = "retired"
        library = lib.merge(library, _results([_item("A", 0.75)], [_item("C", 0.52)]), "2026-06-09")
        entries = {e["id"]: e for e in library["patterns"]}
        self.assertEqual(entries["A"]["status"], "retired")
        self.assertEqual(entries["A"]["rediscovered"], 1)
        self.assertEqual(entries["C"]["status"], "watch")

        for day in ("2026-06-10", "2026-06-11", "2026-06-12"):
            library = lib.merge(library, _results(), day)
        ids = {e["id"] for e in library["patterns"]}
        self.assertNotIn("C", ids)
        self.assertIn("A", ids)
        self.assertIn("B", ids)
        self.assertEqual(len(library["runs"]), 6)


if __name__ == "__main__":
    unittest.main()
