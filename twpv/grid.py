import numpy as np
import pandas as pd

from . import settings


def lag(array, k, fill=np.nan):
    if k <= 0:
        return array
    out = np.empty_like(array)
    out[:k] = fill
    out[k:] = array[:-k]
    return out


def rolling(array, window, min_periods, how):
    frame = pd.DataFrame(array)
    roll = frame.rolling(window, min_periods=min_periods)
    return getattr(roll, how)().to_numpy(dtype=np.float64)


class Grid:
    def __init__(self, panel, disposals=None):
        panel = panel.sort_values(["date", "code"], kind="mergesort")
        self.dates = np.array(sorted(pd.to_datetime(panel["date"]).unique()), dtype="datetime64[D]")
        self.codes = np.array(sorted(panel["code"].astype(str).unique()))
        t_idx = np.searchsorted(self.dates, pd.to_datetime(panel["date"]).to_numpy().astype("datetime64[D]"))
        s_idx = np.searchsorted(self.codes, panel["code"].astype(str).to_numpy())
        T, S = len(self.dates), len(self.codes)
        self.T, self.S = T, S
        last = panel.drop_duplicates("code", keep="last")
        self.names = dict(zip(last["code"].astype(str), last["name"].astype(str)))
        self.markets = dict(zip(last["code"].astype(str), last["market"].astype(str)))

        def wide(column, dtype=np.float64, fill=np.nan):
            out = np.full((T, S), fill, dtype=dtype)
            out[t_idx, s_idx] = pd.to_numeric(panel[column], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan).astype(dtype)
            return out

        present = np.zeros((T, S), dtype=bool)
        present[t_idx, s_idx] = True
        mk = np.zeros((T, S), dtype=np.int8)
        mk[t_idx, s_idx] = np.where(panel["market"].astype(str).to_numpy() == "TSE", 1, 2)
        seen_before = lag(np.cumsum(present, axis=0) > 0, 1, fill=False)
        reappear = present & ~lag(present, 1, fill=False) & seen_before
        prev_mk = lag(pd.DataFrame(np.where(present, mk, np.nan)).ffill().to_numpy(), 1)
        switched = present & np.isfinite(prev_mk) & (prev_mk != mk)
        o, h, l, c, ref = (wide(name) for name in ("open", "high", "low", "close", "ref"))
        vol, trades = wide("vol"), wide("trades")
        bid_p, bid_v, ask_p, ask_v = (wide(name) for name in ("bid_p", "bid_v", "ask_p", "ask_v"))
        event = np.nan_to_num(wide("event"), nan=0.0).astype(np.int8)

        with np.errstate(divide="ignore", invalid="ignore"):
            traded = present & np.isfinite(c) & (c > 0)
            r = np.where(traded, np.log(c / ref), 0.0)
            bad = traded & ~np.isfinite(r)
            brk = (bad | (event == 2) | (np.abs(np.nan_to_num(r, nan=0.0)) > settings.BREAK_THRESHOLD)
                   | reappear | switched)
            r = np.where(brk | ~np.isfinite(r), 0.0, r)
            P = np.cumsum(r, axis=0)
            seg = np.cumsum(brk, axis=0).astype(np.int32)
            lc = np.log(c)
            op = np.where(traded, P + np.log(o) - lc, P)
            hi = np.where(traded, P + np.log(h) - lc, P)
            lo = np.where(traded, P + np.log(l) - lc, P)
            op = np.where(np.isfinite(op), op, P)
            hi = np.where(np.isfinite(hi), hi, P)
            lo = np.where(np.isfinite(lo), lo, P)
            change = np.where(traded, c / ref - 1.0, np.nan)
            lock_up = traded & (change >= settings.LIMIT_THRESHOLD) & ~(ask_p > 0) & (bid_v > 0)
            lock_dn = traded & (change <= -settings.LIMIT_THRESHOLD) & ~(bid_p > 0) & (ask_v > 0)
            vol = np.where(present, np.nan_to_num(vol, nan=0.0), np.nan)
            lot = np.where(traded & (trades > 0), vol / trades, np.nan)

        r_sigma = np.where(traded & ~brk, r, np.nan)
        sigma = rolling(r_sigma, settings.SIGMA_WINDOW, settings.SIGMA_MIN_OBS, "std")
        sigma = np.maximum(sigma, settings.SIGMA_FLOOR)
        traded_ratio = rolling(np.where(present, traded.astype(float), np.nan),
                               settings.SIGMA_WINDOW, settings.SIGMA_WINDOW, "mean")
        vol_ma = lag(rolling(vol, settings.VOL_MA_WINDOW, settings.VOL_MA_WINDOW * 3 // 4, "mean"), 1)
        lot_ma = lag(rolling(lot, settings.VOL_MA_WINDOW, settings.LOT_MA_MIN, "mean"), 1)
        age = np.cumsum(present, axis=0).astype(np.int32)

        disp = np.zeros((T, S), dtype=bool)
        if disposals is not None and not disposals.empty:
            code_pos = {code: i for i, code in enumerate(self.codes)}
            starts = np.searchsorted(self.dates, pd.to_datetime(disposals["start"]).to_numpy().astype("datetime64[D]"))
            ends = np.searchsorted(self.dates, pd.to_datetime(disposals["end"]).to_numpy().astype("datetime64[D]"), side="right")
            for code, a, b in zip(disposals["code"].astype(str), starts, ends):
                j = code_pos.get(code)
                if j is not None and b > a:
                    disp[a:b, j] = True

        window_ok = lag(seg, settings.ENTRY_SPAN[1] - 1, fill=-1) == seg
        elig = (traded & np.isfinite(sigma) & (age >= settings.MIN_HISTORY)
                & (traded_ratio >= settings.MIN_TRADED_RATIO) & window_ok)
        lowest = rolling(P, settings.RUNUP_LOOKBACK + 1, settings.RUNUP_LOOKBACK + 1, "min")
        runup = (P - lowest) >= settings.RUNUP_UNITS * settings.SWING_UNIT * sigma
        exit_pop = elig & runup & (lag(seg, settings.RUNUP_LOOKBACK, fill=-1) == seg)

        self.present, self.traded, self.brk, self.seg = present, traded, brk, seg
        self.reappear, self.switched = reappear, switched
        self.close = c
        self.vol = vol
        self.r = r.astype(np.float32)
        self.P = P
        self.op, self.hi, self.lo = op.astype(np.float32), hi.astype(np.float32), lo.astype(np.float32)
        self.sigma = sigma.astype(np.float32)
        self.vol_ma = vol_ma.astype(np.float32)
        self.lot = lot.astype(np.float32)
        self.lot_ma = lot_ma.astype(np.float32)
        self.lock_up, self.lock_dn, self.disp = lock_up, lock_dn, disp
        self.elig, self.exit_pop = elig, exit_pop

    def date_str(self, i):
        return str(self.dates[i])

    def index_of(self, day):
        return int(np.searchsorted(self.dates, np.datetime64(day, "D")))
