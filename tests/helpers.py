import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeSources:
    def __init__(self, mi="twse_mi_index_20261218.json", odd_after="twse_twt53u_20261218.json"):
        self.mi = mi
        self.odd_after_name = odd_after

    def mi_index(self, day):
        return fixture(self.mi)

    def block_single(self, day):
        return fixture("twse_bfiauu_s_20261218.json")

    def basket_list(self, day):
        return fixture("twse_bfiauu_m_20261218.json")

    def basket_detail(self, day, basket):
        return fixture(f"twse_bfiauu_d_{basket['sub']}.json")

    def fixed_price(self, day):
        return fixture("twse_bft41u_20261218.json")

    def odd_after(self, day):
        return fixture(self.odd_after_name)

    def odd_intraday(self, day):
        return fixture("twse_twtc7u_20261218.json")

    def otc(self, day):
        return fixture("tpex_otc_20261218.json")

    def daily_quotes(self, day):
        return fixture("tpex_dailyquotes_20261218.json")
