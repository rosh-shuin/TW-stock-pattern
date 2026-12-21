import unittest

import numpy as np
import pandas as pd

from twpv.grid import Grid


def _row(day, code, market, close=10.0, ref=10.0):
    return {"date": day, "code": code, "name": code, "market": market, "open": close, "high": close, "low": close,
            "close": close, "ref": ref, "vol": 1000.0, "trades": 1.0, "bid_p": np.nan, "bid_v": np.nan,
            "ask_p": np.nan, "ask_v": np.nan, "event": 0}


class GridBreakTests(unittest.TestCase):
    def setUp(self):
        days = pd.bdate_range("2026-01-05", periods=12)
        rows = []
        for i, day in enumerate(days):
            rows.append(_row(day, "1111", "TSE"))
            if i not in (5, 6):
                rows.append(_row(day, "2222", "OTC"))
            rows.append(_row(day, "3333", "OTC" if i < 6 else "TSE"))
            if i == 9:
                rows.append(_row(day, "4444", "TSE", close=11.5, ref=10.0))
            elif i > 9:
                rows.append(_row(day, "4444", "TSE"))
        self.grid = Grid(pd.DataFrame(rows))
        self.col = {code: i for i, code in enumerate(self.grid.codes)}

    def breaks(self, code):
        return list(np.nonzero(self.grid.brk[:, self.col[code]])[0])

    def test_continuous_stock_has_no_break(self):
        self.assertEqual(self.breaks("1111"), [])

    def test_reappearance_after_absence_is_a_break(self):
        self.assertEqual(self.breaks("2222"), [7])
        self.assertEqual(self.grid.seg[11, self.col["2222"]], 1)

    def test_market_switch_is_a_break(self):
        self.assertEqual(self.breaks("3333"), [6])

    def test_first_listing_day_is_not_a_reappearance(self):
        self.assertEqual(self.breaks("4444"), [9])
        self.assertTrue(self.grid.switched.sum() == 1)
        self.assertTrue(self.grid.reappear.sum() == 1)


if __name__ == "__main__":
    unittest.main()
