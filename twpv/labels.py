import numpy as np

from . import settings


def barrier_labels(P, seg, sigma, start, up_units, down_units, cap, win_on_up):
    T, S = P.shape
    unit = settings.SWING_UNIT * sigma.astype(np.float64)
    upper = P + up_units * unit
    lower = P - down_units * unit
    out = np.full((T, S), np.nan, dtype=np.float32)
    active = start & np.isfinite(unit)
    for k in range(1, cap + 1):
        if k >= T:
            break
        rows = slice(0, T - k)
        live = active[rows]
        if not live.any():
            break
        same = seg[k:] == seg[rows]
        future = P[k:]
        hit_up = live & same & (future >= upper[rows])
        hit_dn = live & same & (future <= lower[rows])
        broken = live & ~same
        view = out[rows]
        if win_on_up:
            view[hit_up] = 1.0
            view[hit_dn & ~hit_up] = 0.0
        else:
            view[hit_dn] = 1.0
            view[hit_up & ~hit_dn] = 0.0
        done = hit_up | hit_dn | broken
        active[rows] &= ~done
    horizon_ok = (np.arange(T) + cap < T)[:, None]
    out[active & horizon_ok] = 0.0
    return out


def entry_labels(grid):
    return barrier_labels(grid.P, grid.seg, grid.sigma, grid.elig, settings.ENTRY_UP, settings.ENTRY_DOWN,
                          settings.ENTRY_CAP, True)


def exit_labels(grid):
    return barrier_labels(grid.P, grid.seg, grid.sigma, grid.exit_pop, settings.EXIT_UP, settings.EXIT_DOWN,
                          settings.EXIT_CAP, False)
