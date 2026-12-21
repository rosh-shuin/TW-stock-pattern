import numpy as np
import pandas as pd

from .build import PANEL_COLUMNS


def synthetic_panel(n_stocks=400, n_days=900, seed=7, event_rate=0.004, drift=0.35, drift_days=25,
                    volume_jump=4.0, start="2022-01-03"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    codes = [str(1101 + i) for i in range(n_stocks)]
    sigma = rng.uniform(0.012, 0.035, n_stocks)
    beta = rng.uniform(0.5, 1.5, n_stocks)
    market = rng.normal(0.0, 0.008, n_days)
    r = market[:, None] * beta[None, :] + rng.standard_normal((n_days, n_stocks)) * sigma[None, :]
    events = rng.random((n_days, n_stocks)) < event_rate
    events[:100] = False
    events[-30:] = False
    for t, s in zip(*np.nonzero(events)):
        r[t, s] = 1.6 * sigma[s]
        end = min(n_days, t + 1 + drift_days)
        r[t + 1:end, s] += drift * sigma[s]
    r = np.clip(r, -0.095, 0.095)
    close = 50.0 * np.exp(np.cumsum(r, axis=0))
    ref = np.vstack([close[:1] / np.exp(r[:1]), close[:-1]])
    gap = rng.normal(0.0, 0.3, (n_days, n_stocks)) * sigma[None, :]
    gap[events] = 0.1 * np.broadcast_to(sigma, (n_days, n_stocks))[events]
    open_ = ref * np.exp(np.clip(gap, -0.09, 0.09))
    open_ = np.minimum(np.maximum(open_, ref * 0.905), ref * 1.095)
    spread_hi = np.abs(rng.normal(0.0, 0.4, (n_days, n_stocks))) * sigma[None, :]
    spread_lo = np.abs(rng.normal(0.0, 0.4, (n_days, n_stocks))) * sigma[None, :]
    high = np.minimum(np.maximum(open_, close) * np.exp(spread_hi), ref * 1.1)
    low = np.maximum(np.minimum(open_, close) * np.exp(-spread_lo), ref * 0.9)
    base_volume = rng.lognormal(13.0, 1.0, n_stocks)
    volume = base_volume[None, :] * rng.lognormal(0.0, 0.4, (n_days, n_stocks))
    volume[events] *= volume_jump
    volume = np.round(volume / 1000.0) * 1000.0
    trades = np.maximum(1.0, np.round(volume / rng.uniform(1500, 4000, n_stocks)[None, :]))
    tick = 0.05
    frame = pd.DataFrame({
        "date": np.repeat(dates.values, n_stocks),
        "code": np.tile(codes, n_days),
        "name": np.tile([f"合成{c}" for c in codes], n_days),
        "market": np.tile(["TSE" if i % 2 == 0 else "OTC" for i in range(n_stocks)], n_days),
        "open": open_.ravel(), "high": high.ravel(), "low": low.ravel(), "close": close.ravel(), "ref": ref.ravel(),
        "vol": volume.ravel(), "trades": trades.ravel(),
        "bid_p": (close - tick).ravel(), "bid_v": rng.integers(1, 50, n_days * n_stocks).astype(float),
        "ask_p": (close + tick).ravel(), "ask_v": rng.integers(1, 50, n_days * n_stocks).astype(float),
        "event": 0, "next_ref": np.nan, "vol_total": volume.ravel(),
    })
    return frame.reindex(columns=PANEL_COLUMNS), events
