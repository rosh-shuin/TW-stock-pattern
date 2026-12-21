import tempfile
import unittest
from datetime import date
from pathlib import Path

from twpv import settings, store
from twpv.collect import collect

from helpers import fixture

ROUTES = [
    ("twse/mi_index/", lambda key: "twse_mi_index_20261218.json" if key.endswith("20261218") else "twse_holiday.json"),
    ("twse/bfiauu_s/", lambda key: "twse_bfiauu_s_20261218.json"),
    ("twse/bfiauu_m/", lambda key: "twse_bfiauu_m_20261218.json"),
    ("twse/bfiauu_d/", lambda key: f"twse_bfiauu_d_{key.split('_')[2]}.json"),
    ("twse/bft41u/", lambda key: "twse_bft41u_20261218.json"),
    ("twse/twt53u/", lambda key: "twse_twt53u_20261218.json"),
    ("twse/twtc7u/", lambda key: "twse_twtc7u_20261218.json"),
    ("twse/twt49u/", lambda key: "twse_twt49u_202612.json"),
    ("twse/twtauu/", lambda key: "twse_twtauu_2026.json"),
    ("twse/punish/", lambda key: "twse_punish_202612.json"),
    ("tpex/otc/", lambda key: "tpex_otc_20261218.json"),
    ("tpex/dailyquotes/", lambda key: "tpex_dailyquotes_20261218.json"),
    ("tpex/disposal/", lambda key: "tpex_disposal_202612.json"),
]


class FakeFetcher:
    def __init__(self):
        self.count = 0
        self.keys = []

    def log(self, *args):
        pass

    def cached(self, key):
        return None

    def get(self, key, url, host, classify, final, refresh=False):
        self.count += 1
        self.keys.append(key)
        for prefix, pick in ROUTES:
            if key.startswith(prefix):
                return fixture(pick(key))
        raise AssertionError(key)


class CollectTests(unittest.TestCase):
    def test_collect_builds_trading_days_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = (settings.PANEL_FILE, settings.EVENTS_FILE, settings.DISPOSAL_FILE)
            settings.PANEL_FILE = Path(tmp) / "panel.parquet"
            settings.EVENTS_FILE = Path(tmp) / "events.parquet"
            settings.DISPOSAL_FILE = Path(tmp) / "disposal.parquet"
            try:
                fetcher = FakeFetcher()
                panel, stopped = collect(fetcher, date(2026, 12, 17), date(2026, 12, 19), log=lambda *_: None)
                self.assertIsNone(stopped)
                self.assertEqual(list(panel["date"].dt.date.unique()), [date(2026, 12, 18)])
                self.assertIn("2344", set(panel["code"]))
                self.assertIn("3259", set(panel["code"]))
                self.assertTrue(any("bfiauu_d" in key for key in fetcher.keys))
                again = FakeFetcher()
                panel2, _ = collect(again, date(2026, 12, 17), date(2026, 12, 19), log=lambda *_: None)
                self.assertEqual(len(panel2), len(panel))
                self.assertFalse(any("bft41u" in key for key in again.keys))
                disposals = store.load_disposals()
                self.assertEqual(set(disposals["code"]), {"1795", "6614", "6241"})
                events = store.load_events()
                self.assertIn("2330", set(events["code"]))
            finally:
                settings.PANEL_FILE, settings.EVENTS_FILE, settings.DISPOSAL_FILE = saved


if __name__ == "__main__":
    unittest.main()
