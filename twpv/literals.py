import math
import re

import numpy as np

from . import settings
from .grid import lag

BAR_THRESHOLDS = {
    "ret": ((">=", 0.3), (">=", 1.0), (">=", 2.0), ("<=", -0.3), ("<=", -1.0), ("<=", -2.0)),
    "body": ((">=", 0.3), (">=", 1.0), (">=", 2.0), ("<=", -0.3), ("<=", -1.0), ("<=", -2.0)),
    "gap": ((">=", 0.5), (">=", 1.5), ("<=", -0.5), ("<=", -1.5)),
    "ush": ((">=", 0.5), (">=", 1.5)),
    "lsh": ((">=", 0.5), (">=", 1.5)),
    "vr": ((">=", 0.4), (">=", 1.0), (">=", 1.6), ("<=", -0.4), ("<=", -1.0)),
    "lot": ((">=", 0.5), ("<=", -0.5)),
}
FLAGS = ("lu", "ld", "nt", "disp")
PAIR_FIELDS = ("cl", "hi", "lo", "vol")
CUM_THRESHOLDS = ((">=", 2), (">=", 4), ("<=", -2), ("<=", -4))
EXTREMES = ("high", "low", "volmax", "volmin")

FEATURE_NAMES = {"ret": "報酬", "body": "K棒實體", "gap": "開盤跳空", "ush": "上影線", "lsh": "下影線",
                 "vr": "成交量/前20日均量", "lot": "每筆成交股數/前20日均值"}
FLAG_NAMES = {"lu": "收盤漲停且鎖住", "ld": "收盤跌停且鎖住", "nt": "整股無成交", "disp": "處置期間"}
FIELD_NAMES = {"cl": "收盤", "hi": "最高", "lo": "最低", "vol": "成交量"}
EXTREME_NAMES = {"high": "收盤高於前{n}日最高價", "low": "收盤低於前{n}日最低價",
                 "volmax": "成交量大於前{n}日每日成交量", "volmin": "成交量小於前{n}日每日成交量"}

_BAR = re.compile(r"^(ret|body|gap|ush|lsh|vr|lot)@(\d+)(>=|<=)(-?[\d.]+)$")
_FLAG = re.compile(r"^(lu|ld|nt|disp)@(\d+)$")
_PAIR = re.compile(r"^(cl|hi|lo|vol)@(\d+)([<>])(cl|hi|lo|vol)@(\d+)$")
_CUM = re.compile(r"^cum(\d+)(>=|<=)(-?[\d.]+)$")
_EXT = re.compile(r"^(high|low|volmax|volmin)(\d+)$")


def _num(value):
    return f"{value:g}"


def literal_ids(kind):
    entry = kind == "entry"
    max_span = settings.ENTRY_SPAN[1] if entry else settings.EXIT_SPAN[1]
    spans = settings.ENTRY_AGG_SPANS if entry else settings.EXIT_AGG_SPANS
    ids = []
    for k in range(max_span):
        for feat, thresholds in BAR_THRESHOLDS.items():
            for op, th in thresholds:
                ids.append(f"{feat}@{k}{op}{_num(th)}")
        for flag in FLAGS:
            ids.append(f"{flag}@{k}")
    pairs = [(0, j) for j in range(1, max_span)] + [(j, j + 1) for j in range(1, max_span - 1)]
    for a, b in pairs:
        for field in PAIR_FIELDS:
            ids.append(f"{field}@{a}>{field}@{b}")
            ids.append(f"{field}@{a}<{field}@{b}")
    for sp in spans:
        for op, th in CUM_THRESHOLDS:
            ids.append(f"cum{sp}{op}{_num(th)}")
        for name in EXTREMES:
            ids.append(f"{name}{sp}")
    return ids


def _day(k):
    return "D0" if k == 0 else f"D-{k}"


def info(lid):
    m = _BAR.match(lid)
    if m:
        feat, k, op, th = m.group(1), int(m.group(2)), m.group(3), float(m.group(4))
        sign = "≥" if op == ">=" else "≤"
        if feat in ("vr", "lot"):
            text = f"{_day(k)} {FEATURE_NAMES[feat]} {sign} {math.exp(th):.2f} 倍"
        else:
            text = f"{_day(k)} {FEATURE_NAMES[feat]} {sign} {th:+g}σ"
        return {"span": k + 1, "slot": f"{feat}@{k}{op}", "label": text, "source": ("bar", feat, k)}
    m = _FLAG.match(lid)
    if m:
        flag, k = m.group(1), int(m.group(2))
        return {"span": k + 1, "slot": f"{flag}@{k}", "label": f"{_day(k)} {FLAG_NAMES[flag]}", "source": ("flag", flag, k)}
    m = _PAIR.match(lid)
    if m:
        field, a, rel, b = m.group(1), int(m.group(2)), m.group(3), int(m.group(5))
        word = "高於" if rel == ">" else "低於"
        extra = f"（差 ≥ {settings.PRICE_MARGIN:g}σ）" if field != "vol" else f"（≥ {math.exp(settings.VOL_PAIR_MARGIN):.2f} 倍）"
        text = f"{_day(a)} {FIELD_NAMES[field]}{word} {_day(b)} {FIELD_NAMES[field]}{extra}"
        return {"span": max(a, b) + 1, "slot": f"pair:{field}:{min(a, b)}:{max(a, b)}", "label": text,
                "source": ("pair", field, a, b)}
    m = _CUM.match(lid)
    if m:
        sp, op, th = int(m.group(1)), m.group(2), float(m.group(3))
        sign = "≥" if op == ">=" else "≤"
        return {"span": sp, "slot": f"cum{sp}{op}", "label": f"近 {sp} 日累積報酬 {sign} {th:+g}σ", "source": ("cum", sp)}
    m = _EXT.match(lid)
    if m:
        name, sp = m.group(1), int(m.group(2))
        slot = f"ext{sp}" if name in ("high", "low") else f"vext{sp}"
        return {"span": sp, "slot": slot, "label": "D0 " + EXTREME_NAMES[name].format(n=sp - 1), "source": ("ext", name, sp)}
    raise ValueError(f"unknown literal {lid}")


def _threshold(values, lid):
    m = _BAR.match(lid) or _CUM.match(lid)
    op, th = m.group(m.lastindex - 1), float(m.group(m.lastindex))
    with np.errstate(invalid="ignore"):
        return values >= th if op == ">=" else values <= th


class FeatureBank:
    def __init__(self, grid):
        self.g = grid
        with np.errstate(divide="ignore", invalid="ignore"):
            P = grid.P.astype(np.float32)
            prev = P - grid.r
            self.base = {
                "ret": grid.r,
                "body": P - grid.op,
                "gap": grid.op - prev,
                "ush": grid.hi - np.maximum(grid.op, P),
                "lsh": np.minimum(grid.op, P) - grid.lo,
                "vr": np.log((grid.vol + 1000.0) / (grid.vol_ma + 1000.0)).astype(np.float32),
                "lot": np.log((grid.lot + 1.0) / (grid.lot_ma + 1.0)).astype(np.float32),
            }
        self.flags = {"lu": grid.lock_up, "ld": grid.lock_dn, "nt": grid.present & ~grid.traded, "disp": grid.disp}
        self.levels = {"cl": P, "hi": grid.hi, "lo": grid.lo}
        self.sigma = grid.sigma
        self._key = None
        self._value = None

    def _source(self, source):
        if source == self._key:
            return self._value
        kind = source[0]
        g = self.g
        with np.errstate(divide="ignore", invalid="ignore"):
            if kind == "bar":
                feat, k = source[1], source[2]
                value = lag(self.base[feat], k)
                if feat not in ("vr", "lot"):
                    value = value / self.sigma
            elif kind == "flag":
                value = lag(self.flags[source[1]], source[2], fill=False)
            elif kind == "pair":
                field, a, b = source[1], source[2], source[3]
                if field == "vol":
                    value = np.log((lag(g.vol, a) + 1000.0) / (lag(g.vol, b) + 1000.0))
                else:
                    level = self.levels[field]
                    value = (lag(level, a) - lag(level, b)) / self.sigma
            elif kind == "cum":
                sp = source[1]
                value = (g.P - lag(g.P, sp)) / self.sigma
            else:
                name, sp = source[1], source[2]
                if name in ("high", "low"):
                    ref_level = g.hi if name == "high" else g.lo
                    best = lag(ref_level, 1)
                    for j in range(2, sp):
                        other = lag(ref_level, j)
                        best = np.fmax(best, other) if name == "high" else np.fmin(best, other)
                    value = g.P > best if name == "high" else g.P < best
                else:
                    best = lag(g.vol, 1)
                    for j in range(2, sp):
                        other = lag(g.vol, j)
                        best = np.fmax(best, other) if name == "volmax" else np.fmin(best, other)
                    value = g.vol > best if name == "volmax" else g.vol < best
        self._key, self._value = source, value
        return value

    def matrix(self, lid):
        meta = info(lid)
        source = meta["source"]
        value = self._source(source)
        kind = source[0]
        with np.errstate(invalid="ignore"):
            if kind in ("bar", "cum"):
                return _threshold(value, lid)
            if kind in ("flag", "ext"):
                return value.astype(bool)
            rel = ">" if ">" in lid else "<"
            if source[1] == "vol":
                margin = settings.VOL_PAIR_MARGIN
                return value >= margin if rel == ">" else value <= -margin
            margin = settings.PRICE_MARGIN
            return value >= margin if rel == ">" else value <= -margin


def describe(lids):
    return "；".join(info(lid)["label"] for lid in lids)


def span_of(lids):
    return max(info(lid)["span"] for lid in lids)
