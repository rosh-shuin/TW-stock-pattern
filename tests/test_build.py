import unittest
from datetime import date

from twpv import build

from helpers import FakeSources

DAY = date(2026, 12, 18)


class BuildTests(unittest.TestCase):
    def test_twse_board_lot_volume(self):
        frame = build.twse_rows(FakeSources(), DAY, {}).set_index("code")
        self.assertEqual(frame.loc["2344", "vol"], 117243000)
        self.assertEqual(frame.loc["2344", "trades"], 69745 - 2 - 228 - 381 - 14361)
        self.assertEqual(frame.loc["2330", "vol"], 48878000)
        self.assertEqual(frame.loc["9945", "vol"], 17222184 - 8484000 - 352000)
        self.assertEqual(frame.loc["3150", "vol"], 53000)
        for code in ("2344", "2330", "3150"):
            self.assertEqual(frame.loc[code, "vol"] % 1000, 0)

    def test_twse_reference_price(self):
        frame = build.twse_rows(FakeSources(), DAY, {}).set_index("code")
        self.assertAlmostEqual(frame.loc["2344", "ref"], 112.5)
        self.assertAlmostEqual(frame.loc["2330", "ref"], 2090.0)
        self.assertEqual(frame.loc["2330", "event"], 0)

    def test_twse_ex_dividend_day(self):
        src = FakeSources(mi="twse_mi_index_20261210.json")
        with_event = build.twse_rows(src, date(2026, 12, 10), {"2330": 2112.99}).set_index("code")
        self.assertAlmostEqual(with_event.loc["2330", "ref"], 2112.99)
        self.assertEqual(with_event.loc["2330", "event"], 1)
        without = build.twse_rows(src, date(2026, 12, 10), {}).set_index("code")
        self.assertEqual(without.loc["2330", "event"], 2)

    def test_tpex_rows(self):
        frame = build.tpex_rows(FakeSources(), DAY, {"3259": 7.59, "1264": 250.0}).set_index("code")
        self.assertAlmostEqual(frame.loc["3259", "ref"], 7.59)
        self.assertEqual(frame.loc["3259", "event"], 0)
        self.assertEqual(frame.loc["3259", "next_ref"], 8.34)
        self.assertEqual(frame.loc["7743", "event"], 0)

    def test_build_day_and_not_ready(self):
        frame = build.build_day(FakeSources(), DAY, {}, {})
        self.assertEqual(list(frame.columns), build.PANEL_COLUMNS)
        self.assertEqual(set(frame["market"]), {"TSE", "OTC"})
        with self.assertRaises(build.NotReady):
            build.twse_rows(FakeSources(odd_after="twse_holiday.json"), DAY, {})


if __name__ == "__main__":
    unittest.main()
