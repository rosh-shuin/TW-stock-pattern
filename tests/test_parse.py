import math
import unittest
from datetime import date

from twpv import sources
from twpv.util import change_sign, in_universe, roc_date, roc_period, to_float

from helpers import fixture


class ParseTests(unittest.TestCase):
    def test_numbers_and_signs(self):
        self.assertEqual(to_float("123,077,159"), 123077159.0)
        self.assertTrue(math.isnan(to_float("----")))
        self.assertTrue(math.isnan(to_float("除息 ")))
        self.assertEqual(to_float("-0.10 "), -0.10)
        self.assertEqual(change_sign("<p style= color:green>-</p>"), -1.0)
        self.assertEqual(change_sign("<p style= color:red>+</p>"), 1.0)
        self.assertIsNone(change_sign("<p>X</p>"))
        self.assertEqual(change_sign("<p> </p>"), 0.0)

    def test_dates_and_universe(self):
        self.assertEqual(roc_date("115年12月10日"), date(2026, 12, 10))
        self.assertEqual(roc_date("115/01/12"), date(2026, 1, 12))
        self.assertEqual(roc_period("115/12/21～115/12/28"), (date(2026, 12, 21), date(2026, 12, 28)))
        self.assertEqual(roc_period("115/12/18~115/12/24"), (date(2026, 12, 18), date(2026, 12, 24)))
        self.assertTrue(in_universe("2330", "台積電"))
        self.assertTrue(in_universe("4763", "材料*-KY"))
        self.assertFalse(in_universe("0050"))
        self.assertFalse(in_universe("2881A"))
        self.assertFalse(in_universe("910322"))
        self.assertFalse(in_universe("9103", "美德醫療-DR"))
        self.assertFalse(in_universe("35642"))

    def test_status(self):
        self.assertEqual(sources.mi_index_status(fixture("twse_mi_index_20261218.json")), "ok")
        self.assertEqual(sources.mi_index_status(fixture("twse_holiday.json")), "empty")
        self.assertEqual(sources.tpex_status(fixture("tpex_holiday_otc.json")), "empty")
        self.assertEqual(sources.tpex_status(fixture("tpex_otc_20261218.json")), "ok")

    def test_mi_index(self):
        frame = sources.parse_mi_index(fixture("twse_mi_index_20261218.json")).set_index("code")
        self.assertEqual(sorted(frame.index), ["1101", "2330", "2344", "3150", "9945"])
        self.assertEqual(frame.loc["2344", "vol_total"], 123077159)
        self.assertEqual(frame.loc["2344", "sign"], -1.0)
        self.assertEqual(frame.loc["2344", "chg"], 11.0)
        self.assertTrue(math.isnan(frame.loc["2344", "bid_p"]))
        self.assertTrue(math.isnan(frame.loc["1101", "close"]))

    def test_block_tables(self):
        single = sources.parse_block_single(fixture("twse_bfiauu_s_20261218.json")).set_index("code")
        self.assertEqual(single.loc["2330", "shares"], 3976000)
        self.assertEqual(single.loc["2330", "n"], 10)
        self.assertEqual(single.loc["2344", "shares"], 4392000)
        self.assertEqual(single.loc["2905", "shares"], 36000000)
        baskets = sources.parse_basket_list(fixture("twse_bfiauu_m_20261218.json"))
        self.assertEqual([b["buyNo"] for b in baskets], ["1440Y0011", "1650D5001", "8900V0005"])
        detail = sources.parse_basket_detail(fixture("twse_bfiauu_d_1.json")).set_index("code")
        self.assertEqual(detail.loc["9945", "shares"], 352000)

    def test_after_hours_tables(self):
        fixed = sources.parse_fixed_price(fixture("twse_bft41u_20261218.json")).set_index("code")
        self.assertNotIn("0050", fixed.index)
        self.assertEqual(fixed.loc["2344", "shares"], 435000)
        self.assertEqual(fixed.loc["2344", "n"], 228)
        odd_a = sources.parse_odd(fixture("twse_twt53u_20261218.json")).set_index("code")
        self.assertEqual(odd_a.loc["2344", "shares"], 24917)
        odd_i = sources.parse_odd(fixture("twse_twtc7u_20261218.json")).set_index("code")
        self.assertEqual(odd_i.loc["2344", "shares"], 982242)
        self.assertEqual(odd_i.loc["2344", "n"], 14361)

    def test_events_and_disposals(self):
        ex = sources.parse_exright(fixture("twse_twt49u_202612.json"))
        self.assertEqual(ex.iloc[0]["date"], date(2026, 12, 10))
        self.assertAlmostEqual(ex.iloc[0]["ref"], 2112.99)
        cr = sources.parse_capred(fixture("twse_twtauu_2026.json")).set_index("code")
        self.assertAlmostEqual(cr.loc["1414", "ref"], 18.27)
        punish = sources.parse_punish(fixture("twse_punish_202612.json")).set_index("code")
        self.assertEqual(sorted(punish.index), ["1795", "6614"])
        self.assertEqual(punish.loc["1795", "start"], date(2026, 12, 18))
        self.assertEqual(punish.loc["1795", "end"], date(2026, 12, 24))
        tpex = sources.parse_tpex_disposal(fixture("tpex_disposal_202612.json")).set_index("code")
        self.assertEqual(list(tpex.index), ["6241"])
        self.assertEqual(tpex.loc["6241", "name"], "鑫永洋")
        self.assertEqual(tpex.loc["6241", "end"], date(2026, 12, 24))

    def test_tpex_tables(self):
        otc = sources.parse_otc(fixture("tpex_otc_20261218.json")).set_index("code")
        self.assertEqual(sorted(otc.index), ["1264", "3259", "7743"])
        self.assertEqual(otc.loc["3259", "vol"], 64000)
        self.assertEqual(otc.loc["3259", "chg"], 0.75)
        self.assertEqual(otc.loc["3259", "ask_p"], 0.0)
        self.assertTrue(math.isnan(otc.loc["7743", "close"]))
        dq = sources.parse_daily_quotes(fixture("tpex_dailyquotes_20261218.json")).set_index("code")
        self.assertEqual(dq.loc["3259", "next_ref"], 8.34)
        self.assertEqual(dq.loc["1259", "next_ref"], 72.0)
        self.assertNotIn("00697B", dq.index)


if __name__ == "__main__":
    unittest.main()


class Schema2021Tests(unittest.TestCase):
    MI_FIELDS = ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價", "最低價", "收盤價",
                 "漲跌(+/-)", "漲跌價差", "最後揭示買價", "最後揭示買量", "最後揭示賣價", "最後揭示賣量", "本益比"]
    ODD_AFTER_FIELDS = ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "成交價",
                        "最後揭示買價", "最後揭示買量", "最後揭示賣價", "最後揭示賣量"]
    ODD_INTRA_FIELDS = ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "當日第一次成交價", "當日最後一次成交價",
                        "當日最高價", "當日最低價", "最後揭示買價", "最後揭示買量", "最後揭示賣價", "最後揭示賣量"]
    DQ_FIELDS = ["代號", "名稱", "收盤", "漲跌", "開盤", "最高", "最低", "均價", "成交股數", "成交金額(元)", "成交筆數",
                 "最後買價", "最後買量(千股)", "最後賣價", "最後賣量(千股)", "發行股數", "次日 參考價", "次日 漲停價", "次日 跌停價"]

    def test_board_lot_remainder_on_first_backfill_day(self):
        mi = {"stat": "OK", "tables": [{"title": "110年12月01日 每日收盤行情(全部(不含權證、牛熊證、可展延牛熊證))",
                                        "fields": self.MI_FIELDS, "data": [
            ["2330", "台積電", "30,119,408", "15,695", "18,021,861,252", "596.00", "603.00", "594.00", "600.00",
             "<p style= color:red>+</p>", "4.00", "600.00", "661", "601.00", "8", "27.15"],
            ["2344", "華邦電", "74,075,518", "32,385", "2,392,146,118", "31.85", "32.65", "31.50", "32.40",
             "<p style= color:red>+</p>", "0.35", "32.40", "24", "32.45", "266", "13.22"]]}]}
        odd_after = {"stat": "OK", "fields": self.ODD_AFTER_FIELDS, "data": [
            ["2330", "台積電", "16,404", "533", "9,858,804", "601.00", "600.00", "69,139", "601.00", "20,626"],
            ["2344", "華邦電", "11,556", "76", "374,394", "32.40", "32.40", "151,065", "32.45", "7,460"]]}
        odd_intra = {"stat": "OK", "fields": self.ODD_INTRA_FIELDS, "data": [
            ["2330", "台積電", "243,004", "5,617", "145,397,438", "595.00", "601.00", "602.00", "595.00", "601.00", "5,407", "602.00", "9,188"],
            ["2344", "華邦電", "92,962", "2,429", "3,008,974", "32.05", "32.40", "32.55", "32.05", "32.40", "1,917", "32.45", "486"]]}
        base = sources.parse_mi_index(mi).set_index("code")
        oa = sources.parse_odd(odd_after).set_index("code")
        oi = sources.parse_odd(odd_intra).set_index("code")
        self.assertAlmostEqual(base.loc["2330", "close"] - base.loc["2330", "sign"] * base.loc["2330", "chg"], 596.0)
        for code, expected in (("2330", 29860000), ("2344", 73971000)):
            remainder = base.loc[code, "vol_total"] - oa.loc[code, "shares"] - oi.loc[code, "shares"]
            self.assertEqual(remainder, expected)
            self.assertEqual(remainder % 1000, 0)

    def test_tpex_quotes_2021_field_names(self):
        dq = {"stat": "ok", "tables": [{"title": "上櫃股票行情", "fields": self.DQ_FIELDS, "data": [
            ["3259", "鑫創", "27.40", "0.00 ", "27.35", "27.40", "27.00", "27.24", "63,910", "1,740,707", "56",
             "27.35", "5", "27.40", "14", "74,687,642", "27.40", "30.10", "24.70"],
            ["3064", "泰偉", " ---", "--- ", "---", "---", "---", "13.00", "52", "676", "1",
             "13.45", "2", "14.15", "1", "26,738,425", "13.45", "14.75", "12.15"]]}]}
        frame = sources.parse_daily_quotes(dq).set_index("code")
        self.assertEqual(frame.loc["3259", "next_ref"], 27.40)
        self.assertEqual(frame.loc["3064", "next_ref"], 13.45)
        self.assertTrue(math.isnan(frame.loc["3064", "close_all"]))
        self.assertEqual(frame.loc["3064", "vol_all"], 52)
