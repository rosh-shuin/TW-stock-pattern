"""Kronos 滾動微調實驗：先訓練、後測試，每 5 個交易日用最新資料更新一次（只在 kronos-experiment 分支執行）。

事先固定的做法（mini 與 small 相同）：
- 資料：上市＋上櫃普通股的還原日 K（開高低收、成交量；成交金額照 Kronos 預設以 成交量 × 四價平均 補上），
  與前一次實驗同一份資料快照。
- 視窗：照官方微調設定，前 90 日 + 後 10 日 + 1（共 101 日），以前 90 日的平均與標準差標準化、截在 ±5；
  視窗內必須連續上市、沒有資料斷點。分詞器不動，只訓練預測模型；損失與官方相同（下一個代碼的交叉熵）。
- 暖身訓練：視窗結尾 ≤ 2025-03-31 的資料訓練；結尾在 2025-04-01～06-30 的視窗當驗證集，挑最佳權重。
  每輪隨機 100,000 個視窗、batch 50、AdamW（lr 4e-5、beta 0.9/0.95、weight decay 0.1）、
  OneCycle（pct_start 0.03、div_factor 10）、梯度截斷 3.0；最多 mini 5 輪、small 2 輪，驗證損失連續 2 輪沒改善就停。
- 滾動更新：暖身截止日之後的每個格點日（2024-07-01 起每 5 個交易日），先用「上一個格點日之後、到這一天為止」
  結尾的新視窗隨機取一半，加上一半數量、結尾在過去 250 個交易日內的舊視窗一起訓練一遍（lr 1e-5 固定）；
  2025-07-01 起的格點日接著預測。訓練與預測都只用到當天收盤以前的資料。
- 預測：與前一次實驗同一批（日期、股票）組合中 2025-07-01 以後的部分；前 90 日、預測 5 日、溫度 1.0、
  top_p 0.9、5 條路徑平均；同一組合的亂數種子在各版本相同。
- 對照：同設定但未微調的 Kronos（前 90 日）；前一次實驗的長上下文零樣本結果；樸素預測。
- 主要檢定（每個模型 × T+3/T+5）：
  P1 微調版方向命中率同時顯著高於 50% 與同日隨機基準；
  P2 微調版四價都在 ±2% 內的比例顯著高於樸素 K 棒；
  P3 微調版方向命中率顯著高於未微調版（同一批組合配對比較）。
  共 12 個檢定，BH 控制 FDR 10%；標準誤依日期與股票兩向群聚。

用法：
  python experiments/kronos_roll.py smoke
  python experiments/kronos_roll.py zeroshot --model mini
  python experiments/kronos_roll.py roll --model mini --max-minutes 320     # 0 完成、75 時間到需接續
  python experiments/kronos_roll.py status --model mini                     # phase=new/warm/roll/done
  python experiments/kronos_roll.py ready                                    # ready=兩個都跑完、any=至少一個跑完
  python experiments/kronos_roll.py evaluate      # 兩個都完成→正式結果；只有一個完成→暫時結果（不下判定）
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import kronos_ohlc as ko  # noqa: E402
from twpv.stats import benjamini_hochberg  # noqa: E402

LOOKBACK, PREDICT = 90, 10
WINDOW = LOOKBACK + PREDICT + 1
CLIP = 5.0
TRAIN_END, VAL_END, TEST_START = "2025-03-31", "2025-06-30", "2025-07-01"
EPOCH_WINDOWS, VAL_WINDOWS, BATCH = 100_000, 20_000, 50
LR_WARM, LR_ROLL, BETAS, WEIGHT_DECAY, GRAD_CLIP = 4e-5, 1e-5, (0.9, 0.95), 0.1, 3.0
MAX_EPOCHS, PATIENCE = {"mini": 5, "small": 2}, 2
NEW_FRACTION, REPLAY_RATIO, REPLAY_DAYS = 0.5, 0.5, 250
SAMPLES, FORECAST_BATCH = 5, 32
DONE, CONTINUE = 0, 75
STATE, ZS, LONG = ROOT / "state", ROOT / "zs", ROOT / "long"
RESULTS, SMOKE_DIR = ROOT / "experiments" / "results", ROOT / "smoke"
SMOKE = {"epoch_windows": 150, "val_windows": 100, "week_windows": 100, "test_weeks": 2, "pairs": 6}
COLUMNS = ["t", "j"] + [f"{p}{d}" for d in range(1, ko.PRED_LEN + 1) for p in ("o", "h", "l", "c")]
_SETUP = []


class Windows:
    """101 日視窗的結尾位置 (e, j)：頭尾都在市、同一段資料（中間沒有斷點或下市再上市）。"""

    def __init__(self, grid):
        self.grid = grid
        head, tail = slice(0, grid.T - WINDOW + 1), slice(WINDOW - 1, grid.T)
        ok = (grid.seg[tail] == grid.seg[head]) & grid.present[tail] & grid.present[head]
        e, j = np.nonzero(ok)
        self.e, self.j = (e + WINDOW - 1).astype(np.int64), j.astype(np.int64)
        stamps = pd.to_datetime(grid.dates)
        self.stamp = np.stack([np.zeros(grid.T), np.zeros(grid.T), stamps.weekday, stamps.day, stamps.month],
                              axis=1).astype(np.float32)

    def between(self, lo, hi):
        """結尾在 (lo, hi] 的視窗編號。"""
        return np.nonzero((self.e > lo) & (self.e <= hi))[0]

    def batch(self, idx):
        g = self.grid
        xs, ss = [], []
        for k in idx:
            e, j = self.e[k], self.j[k]
            rows = slice(e - WINDOW + 1, e + 1)
            o, h, l, c = (np.exp(a[rows, j].astype(np.float64)) for a in (g.op, g.hi, g.lo, g.P))
            v = np.nan_to_num(g.vol[rows, j], nan=0.0)
            x = np.stack([o, h, l, c, v, v * (o + h + l + c) / 4], axis=1)
            mean, std = x[:LOOKBACK].mean(axis=0), x[:LOOKBACK].std(axis=0)
            xs.append(np.clip((x - mean) / (std + 1e-5), -CLIP, CLIP))
            ss.append(self.stamp[rows])
        return np.asarray(xs, dtype=np.float32), np.asarray(ss, dtype=np.float32)


class Setup:
    """資料、視窗、格點日與測試組合（每個行程只算一次）。"""

    def __init__(self):
        self.grid = grid = ko.load_grid()
        self.windows = Windows(grid)
        self.dates, pairs = ko.build_pairs(grid)
        self.cutoff, self.val_end = self._last(TRAIN_END), self._last(VAL_END)
        self.test_start = grid.index_of(TEST_START)
        self.by_date = {}
        for t, j in pairs:
            if t >= self.test_start:
                self.by_date.setdefault(int(t), []).append(int(j))
        self.weeks = [k for k, g in enumerate(self.dates) if g > self.cutoff]

    def _last(self, day):
        i = self.grid.index_of(day)
        return i - 1 if i >= self.grid.T or self.grid.date_str(i) > day else i

    def plan(self, week):
        """第 week 個格點日的更新：新視窗取一半，加上一半數量的舊視窗。"""
        g = int(self.dates[week])
        prev = int(self.dates[week - 1]) if week > 0 and self.dates[week - 1] > self.cutoff else self.cutoff
        rng = np.random.default_rng(910_000 + g)
        new = self.windows.between(prev, g)
        new = rng.choice(new, size=int(len(new) * NEW_FRACTION), replace=False) if len(new) else new
        old = self.windows.between(max(g - REPLAY_DAYS, 0) - 1, prev)
        old = rng.choice(old, size=min(len(old), int(len(new) * REPLAY_RATIO)), replace=False) if len(old) else old
        idx = np.concatenate([new, old]).astype(np.int64)
        rng.shuffle(idx)
        return g, idx


def setup():
    if not _SETUP:
        _SETUP.append(Setup())
    return _SETUP[0]


def load_models(name, weights=None):
    import torch
    sys.path.insert(0, str(ROOT / "kronos"))
    from model import Kronos, KronosTokenizer
    torch.set_num_threads(os.cpu_count() or 4)
    spec = ko.MODELS[name]
    tokenizer = KronosTokenizer.from_pretrained(spec["tokenizer"])
    model = Kronos.from_pretrained(spec["model"])
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    tokenizer.eval()
    for p in tokenizer.parameters():
        p.requires_grad_(False)
    return tokenizer, model


def _loss(model, tokenizer, xb, sb):
    import torch
    x, s = torch.from_numpy(xb), torch.from_numpy(sb)
    with torch.no_grad():
        s1, s2 = tokenizer.encode(x, half=True)
    logits = model(s1[:, :-1], s2[:, :-1], s[:, :-1, :])
    loss, _, _ = model.head.compute_loss(logits[0], logits[1], s1[:, 1:], s2[:, 1:])
    return loss


def train_pass(model, tokenizer, windows, idx, optimizer, scheduler=None, start=0, deadline=None, seed=0):
    """依序訓練 idx 的每個 batch；時間到就回傳停下的 batch 位置。"""
    import torch
    model.train()
    losses = []
    for step in range(start, math.ceil(len(idx) / BATCH)):
        if deadline and time.time() > deadline:
            return step, losses
        torch.manual_seed(seed * 100_003 + step)
        xb, sb = windows.batch(idx[step * BATCH:(step + 1) * BATCH])
        loss = _loss(model, tokenizer, xb, sb)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.item()))
    return None, losses


def validate(model, tokenizer, windows, idx):
    import torch
    model.eval()
    total = 0.0
    with torch.no_grad():
        for step in range(math.ceil(len(idx) / BATCH)):
            torch.manual_seed(7 + step)
            xb, sb = windows.batch(idx[step * BATCH:(step + 1) * BATCH])
            total += float(_loss(model, tokenizer, xb, sb).item()) * len(xb)
    return total / max(len(idx), 1)


def forecast(model, tokenizer, name, grid, t, stocks, seed_base):
    import torch
    sys.path.insert(0, str(ROOT / "kronos"))
    from model import KronosPredictor
    model.eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=ko.MODELS[name]["context"])
    rows = []
    for k in range(0, len(stocks), FORECAST_BATCH):
        chunk = stocks[k:k + FORECAST_BATCH]
        torch.manual_seed(seed_base + k)
        frames, xs, ys = zip(*(ko.series(grid, t, j, LOOKBACK) for j in chunk))
        preds = predictor.predict_batch(list(frames), list(xs), list(ys), pred_len=ko.PRED_LEN, T=ko.TEMPERATURE,
                                        top_k=0, top_p=ko.TOP_P, sample_count=SAMPLES, verbose=False)
        for j, pred in zip(chunk, preds):
            rows.append([t, j, *pred[["open", "high", "low", "close"]].to_numpy(dtype=np.float64).reshape(-1)])
    return rows


def _smoke_targets(s):
    dates = sorted(s.by_date)[: SMOKE["test_weeks"]]
    return {t: s.by_date[t][: SMOKE["pairs"]] for t in dates}


def roll(name, state=None, max_minutes=None, smoke=False):
    """暖身訓練＋每週更新與預測；可中斷、可接續（狀態都存在 state/<模型>）。"""
    import torch
    state = state or STATE
    deadline = time.time() + max_minutes * 60 if max_minutes else None
    s = setup()
    grid, windows = s.grid, s.windows
    folder = state / name
    folder.mkdir(parents=True, exist_ok=True)
    weeks, targets = s.weeks, s.by_date
    if smoke:
        targets = _smoke_targets(s)
        weeks = weeks[:1] + [k for k in weeks if s.dates[k] in targets]
    files = {k: folder / f"{k}.pt" for k in ("model", "optimizer", "scheduler", "best")}
    progress_file, forecast_file = folder / "progress.json", folder / "forecasts.parquet"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {
        "phase": "warm", "epoch": 0, "step": 0, "loss_sum": 0.0, "loss_n": 0, "best_val": None, "bad": 0,
        "week": 0, "weeks": len(weeks), "log": []}
    if progress["phase"] == "done":
        return DONE
    tokenizer, model = load_models(name, files["model"] if files["model"].exists() else None)
    rows = pd.read_parquet(forecast_file).values.tolist() if forecast_file.exists() else []
    per_epoch = SMOKE["epoch_windows"] if smoke else EPOCH_WINDOWS
    epochs = 1 if smoke else MAX_EPOCHS[name]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_WARM if progress["phase"] == "warm" else LR_ROLL,
                                  betas=BETAS, weight_decay=WEIGHT_DECAY)
    scheduler = None
    if progress["phase"] == "warm":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR_WARM, epochs=MAX_EPOCHS[name],
                                                        steps_per_epoch=math.ceil(per_epoch / BATCH),
                                                        pct_start=0.03, div_factor=10)
    if files["optimizer"].exists():
        optimizer.load_state_dict(torch.load(files["optimizer"], map_location="cpu"))
    if scheduler is not None and files["scheduler"].exists():
        scheduler.load_state_dict(torch.load(files["scheduler"], map_location="cpu"))

    def save():
        torch.save(model.state_dict(), files["model"])
        torch.save(optimizer.state_dict(), files["optimizer"])
        if scheduler is not None:
            torch.save(scheduler.state_dict(), files["scheduler"])
        elif files["scheduler"].exists():
            files["scheduler"].unlink()
        pd.DataFrame(rows, columns=COLUMNS).to_parquet(forecast_file, index=False)
        progress_file.write_text(json.dumps(progress, ensure_ascii=False, indent=1))

    started = time.time()
    if progress["phase"] == "warm":
        train_idx = windows.between(-1, s.cutoff)
        val_pool = windows.between(s.cutoff, s.val_end)
        val_idx = np.random.default_rng(5).choice(val_pool, size=min(
            SMOKE["val_windows"] if smoke else VAL_WINDOWS, len(val_pool)), replace=False)
        print(f"{name}: warm-up on {len(train_idx):,} windows ending ≤ {grid.date_str(s.cutoff)}, "
              f"validation {len(val_idx):,} of {len(val_pool):,}", flush=True)
    while progress["phase"] == "warm":
        epoch = progress["epoch"]
        idx = np.random.default_rng(1_000 + epoch).choice(train_idx, size=min(per_epoch, len(train_idx)), replace=False)
        stopped, losses = train_pass(model, tokenizer, windows, idx, optimizer, scheduler, progress["step"], deadline,
                                     seed=epoch)
        progress["loss_sum"] += float(np.sum(losses))
        progress["loss_n"] += len(losses)
        if stopped is not None:
            progress["step"] = stopped
            save()
            print(f"{name}: time budget reached in warm-up epoch {epoch + 1} at step {stopped}", flush=True)
            return CONTINUE
        val = validate(model, tokenizer, windows, val_idx)
        progress["log"].append({"epoch": epoch, "train_loss": progress["loss_sum"] / max(progress["loss_n"], 1),
                                "val_loss": val, "minutes": round((time.time() - started) / 60, 1)})
        print(f"{name}: epoch {epoch + 1} train {progress['log'][-1]['train_loss']:.4f} val {val:.4f}", flush=True)
        if progress["best_val"] is None or val < progress["best_val"]:
            progress["best_val"], progress["bad"] = val, 0
            torch.save(model.state_dict(), files["best"])
        else:
            progress["bad"] += 1
        progress.update(epoch=epoch + 1, step=0, loss_sum=0.0, loss_n=0)
        if progress["epoch"] >= epochs or progress["bad"] >= PATIENCE:
            model.load_state_dict(torch.load(files["best"], map_location="cpu"))
            files["best"].unlink()
            progress.update(phase="roll", week=0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR_ROLL, betas=BETAS, weight_decay=WEIGHT_DECAY)
            scheduler = None
            print(f"{name}: warm-up done, best validation loss {progress['best_val']:.4f}", flush=True)
        save()
    roll_started, done_here = time.time(), 0
    while progress["phase"] == "roll" and progress["week"] < len(weeks):
        if deadline and time.time() > deadline:
            save()
            print(f"{name}: time budget reached before update {progress['week'] + 1}/{len(weeks)}", flush=True)
            return CONTINUE
        g, idx = s.plan(weeks[progress["week"]])
        if smoke:
            idx = idx[: SMOKE["week_windows"]]
        _, losses = train_pass(model, tokenizer, windows, idx, optimizer, seed=500_000 + g)
        made = 0
        if g in targets:
            rows.extend(forecast(model, tokenizer, name, grid, g, targets[g], seed_base=g * 1000))
            made = len(targets[g])
        progress["week"] += 1
        done_here += 1
        progress["log"].append({"week": grid.date_str(g), "windows": int(len(idx)),
                                "train_loss": float(np.mean(losses)) if losses else None, "forecasts": made})
        left = (time.time() - roll_started) / done_here * (len(weeks) - progress["week"]) / 60
        print(f"{name}: update {progress['week']}/{len(weeks)} {grid.date_str(g)} on {len(idx):,} windows, "
              f"loss {progress['log'][-1]['train_loss']:.4f}, {made} forecasts, about {left:.0f} min left", flush=True)
        if progress["week"] % 4 == 0:
            save()
    progress["phase"] = "done"
    save()
    print(f"{name}: done, {len(rows):,} forecasts in total", flush=True)
    return DONE


def zeroshot(name, out=None, targets=None):
    """未微調的 Kronos 對同一批組合預測（前 90 日、同樣的亂數種子）。"""
    out = out or ZS
    s = setup()
    targets = targets or s.by_date
    tokenizer, model = load_models(name)
    rows, started = [], time.time()
    for t in sorted(targets):
        rows.extend(forecast(model, tokenizer, name, s.grid, t, targets[t], seed_base=t * 1000))
        print(f"{s.grid.date_str(t)}: {len(rows):,} forecasts, {time.time() - started:.0f}s", flush=True)
    (out / name).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_parquet(out / name / "forecasts.parquet", index=False)


def benchmark(name):
    """在這台機器上量訓練與預測速度，估計整個實驗要多久。"""
    import torch
    s = setup()
    tokenizer, model = load_models(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_ROLL, betas=BETAS, weight_decay=WEIGHT_DECAY)
    idx = np.random.default_rng(0).choice(s.windows.between(-1, s.cutoff), size=4 * BATCH, replace=False)
    times = []
    for k in range(4):
        began = time.time()
        train_pass(model, tokenizer, s.windows, idx[k * BATCH:(k + 1) * BATCH], optimizer, seed=k)
        times.append(time.time() - began)
    step = float(np.median(times[1:]))
    began = time.time()
    validate(model, tokenizer, s.windows, idx[: 2 * BATCH])
    val = (time.time() - began) / 2
    t = min(s.by_date)
    began = time.time()
    forecast(model, tokenizer, name, s.grid, t, s.by_date[t][:FORECAST_BATCH], seed_base=0)
    batch_seconds = time.time() - began
    week_steps = [math.ceil(len(s.plan(k)[1]) / BATCH) for k in s.weeks]
    forecast_batches = sum(math.ceil(len(v) / FORECAST_BATCH) for v in s.by_date.values())
    hours = {"warm": MAX_EPOCHS[name] * (math.ceil(EPOCH_WINDOWS / BATCH) * step + math.ceil(VAL_WINDOWS / BATCH) * val) / 3600,
             "roll": sum(week_steps) * step / 3600, "forecast": forecast_batches * batch_seconds / 3600}
    info = {"model": name, "train_step_s": round(step, 3), "val_batch_s": round(val, 3),
            "forecast_batch_s": round(batch_seconds, 2), "updates": len(s.weeks), "update_steps": int(sum(week_steps)),
            "test_dates": len(s.by_date), "test_pairs": int(sum(len(v) for v in s.by_date.values())),
            "hours": {k: round(v, 2) for k, v in hours.items()}, "total_hours": round(sum(hours.values()), 2)}
    print("benchmark " + json.dumps(info, ensure_ascii=False), flush=True)
    return info


def smoke():
    """用真模型、少量資料把整條流程（含中斷接續與評估）跑一遍，並量速度。"""
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    state, zs = SMOKE_DIR / "state", SMOKE_DIR / "zs"
    s = setup()
    print(f"data {s.grid.date_str(0)}..{s.grid.date_str(s.grid.T - 1)}, {s.grid.S} stocks, {len(s.windows.e):,} windows; "
          f"warm-up ≤ {s.grid.date_str(s.cutoff)}, validation ≤ {s.grid.date_str(s.val_end)}, "
          f"{len(s.weeks)} updates from {s.grid.date_str(s.dates[s.weeks[0]])}, "
          f"{len(s.by_date)} test dates from {s.grid.date_str(min(s.by_date))}", flush=True)
    infos = []
    for name in ko.MODELS:
        infos.append(benchmark(name))
        assert roll(name, state, max_minutes=1e-6, smoke=True) == CONTINUE
        assert json.loads((state / name / "progress.json").read_text())["phase"] == "warm"
        assert roll(name, state, smoke=True) == DONE
        progress = json.loads((state / name / "progress.json").read_text())
        frame = pd.read_parquet(state / name / "forecasts.parquet")
        assert progress["phase"] == "done" and len(frame) == sum(len(v) for v in _smoke_targets(s).values())
        assert np.isfinite(frame.to_numpy()).all() and not (state / name / "best.pt").exists()
        zeroshot(name, zs, _smoke_targets(s))
        print(f"smoke {name}: ok; log {progress['log']}", flush=True)
    evaluate(state, zs, SMOKE_DIR / "results")
    print("smoke ok; estimated hours " + json.dumps({i["model"]: i["total_hours"] for i in infos}), flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("```\n" + "\n".join(json.dumps(i, ensure_ascii=False) for i in infos) + "\n```\n")


def _phase(name, state=None):
    f = (state or STATE) / name / "progress.json"
    return json.loads(f.read_text())["phase"] if f.exists() else "new"


def _direction(grid, frame, h):
    t, j = frame["t"].to_numpy().astype(np.int64), frame["j"].to_numpy().astype(np.int64)
    move = np.exp(grid.P[t + h, j] - grid.P[t, j]) - 1.0
    pred = frame[f"c{h}"].to_numpy()
    valid = np.isfinite(move) & (move != 0) & np.isfinite(pred)
    return t, j, valid, (np.sign(pred - 1.0) == np.sign(move)), pred, move


def _scores(grid, frame, h, shape_hi, shape_lo):
    t, j, valid, hit, pred_c, move = _direction(grid, frame, h)
    base = ko._same_day_random(t[valid], (pred_c > 1.0)[valid], (move > 0)[valid])
    direction = ko._test(hit[valid].astype(float), base, t[valid], j[valid], 0.5)
    anchor = grid.P[t, j]
    act = {p: np.exp(a[t + h, j] - anchor) for p, a in (("o", grid.op), ("h", grid.hi), ("l", grid.lo), ("c", grid.P))}
    pred = {p: frame[f"{p}{h}"].to_numpy() for p in ("o", "h", "l", "c")}
    naive = {"o": np.ones(len(t)), "c": np.ones(len(t)), "h": np.exp(shape_hi[t, j]), "l": np.exp(shape_lo[t, j])}
    ok = np.isfinite(naive["h"]) & np.isfinite(naive["l"]) & np.all(
        [np.isfinite(pred[p]) & np.isfinite(act[p]) for p in pred], axis=0)
    kr = np.all([np.abs(pred[p] / act[p] - 1.0) <= ko.TOLERANCE for p in pred], axis=0)[ok]
    nv = np.all([np.abs(naive[p] / act[p] - 1.0) <= ko.TOLERANCE for p in pred], axis=0)[ok]
    four = ko._test(kr.astype(float), nv.astype(float), t[ok], j[ok], 0.0)
    err = np.abs(pred["c"] / act["c"] - 1.0)[ok]
    return {"direction": direction, "all_four_2pct": four,
            "close_within": {f"{int(x * 100)}%": float(np.mean(err <= x)) for x in (0.01, 0.02, 0.03)},
            "close_median_err": float(np.median(err)), "rank_ic": ko._rank_ic(t[valid], pred_c[valid] - 1.0, move[valid])}


def evaluate(state=None, zs=None, results_dir=None):
    state, zs, results_dir = state or STATE, zs or ZS, results_dir or RESULTS
    models = [m for m in ko.MODELS if _phase(m, state) == "done"]
    assert models, "no finished model to evaluate"
    final = len(models) == len(ko.MODELS)
    s = setup()
    grid = s.grid
    shape_hi = np.full((grid.T, grid.S), np.nan)
    shape_lo = np.full((grid.T, grid.S), np.nan)
    for target, arr in ((shape_hi, grid.hi - grid.P), (shape_lo, grid.lo - grid.P)):
        csum = np.cumsum(np.nan_to_num(arr.astype(np.float64)), axis=0)
        target[ko.SHAPE_DAYS:] = (csum[ko.SHAPE_DAYS:] - csum[:-ko.SHAPE_DAYS]) / ko.SHAPE_DAYS
    results, primary = {}, []
    for name in models:
        sets = {"tuned": pd.read_parquet(state / name / "forecasts.parquet"),
                "zero90": pd.read_parquet(zs / name / "forecasts.parquet")}
        long_files = sorted(LONG.glob(f"ohlc-{name}-*.parquet"))
        if long_files:
            sets["zero_long"] = pd.concat([pd.read_parquet(p) for p in long_files], ignore_index=True)
        for k, f in sets.items():
            assert not f.duplicated(["t", "j"]).any(), f"{name} {k}: duplicated (date, stock) forecasts"
        keys = set.intersection(*(set(zip(f["t"].astype(int), f["j"].astype(int))) for f in sets.values()))
        frames = {}
        for k, f in sets.items():
            mask = np.fromiter(((a, b) in keys for a, b in zip(f["t"].astype(int), f["j"].astype(int))), bool, len(f))
            frames[k] = f[mask].sort_values(["t", "j"]).reset_index(drop=True)
        progress = json.loads((state / name / "progress.json").read_text())
        model = {"pairs": len(keys), "dates": int(frames["tuned"]["t"].nunique()),
                 "first": grid.date_str(int(frames["tuned"]["t"].min())), "last": grid.date_str(int(frames["tuned"]["t"].max())),
                 "warmup": [x for x in progress["log"] if "epoch" in x],
                 "updates": sum(1 for x in progress["log"] if "week" in x)}
        for h in ko.HORIZONS:
            model[f"h{h}"] = {k: _scores(grid, f, h, shape_hi, shape_lo) for k, f in frames.items()}
            t, j, valid, hit_t, _, _ = _direction(grid, frames["tuned"], h)
            _, _, valid_z, hit_z, _, _ = _direction(grid, frames["zero90"], h)
            both = valid & valid_z
            paired = ko._test(hit_t[both].astype(float), hit_z[both].astype(float), t[both], j[both], 0.5)
            model[f"h{h}"]["tuned_vs_zero90"] = paired
            primary += [(name, h, "P1", model[f"h{h}"]["tuned"]["direction"]["pval"]),
                        (name, h, "P2", model[f"h{h}"]["tuned"]["all_four_2pct"]["pval_e"]),
                        (name, h, "P3", paired["pval_e"])]
        results[name] = model
    verdicts = None
    if final:
        passed = benjamini_hochberg([p for *_, p in primary], ko.FDR_Q)
        verdicts = {f"{n}-T+{h}-{m}": bool(ok) for (n, h, m, _), ok in zip(primary, passed)}
    meta = {"final": final, "models": models,"lookback": LOOKBACK, "predict": PREDICT, "train_end": TRAIN_END, "val_end": VAL_END, "test_start": TEST_START,
            "epoch_windows": EPOCH_WINDOWS, "max_epochs": MAX_EPOCHS, "lr_warm": LR_WARM, "lr_roll": LR_ROLL,
            "new_fraction": NEW_FRACTION, "replay_ratio": REPLAY_RATIO, "samples": SAMPLES,
            "kronos_commit": os.environ.get("KRONOS_COMMIT"), "data_last_date": grid.date_str(grid.T - 1)}
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = "kronos_roll" if final else "kronos_roll_interim"
    (results_dir / f"{stem}_results.json").write_text(json.dumps(
        {"meta": meta, "verdicts": verdicts, "results": results}, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8")
    text = render(meta, verdicts, results)
    (results_dir / f"{stem}_report.md").write_text(text, encoding="utf-8")
    if final:
        for f in results_dir.glob("kronos_roll_interim_*"):
            f.unlink()
    print(text)


def _pct(x):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def render(meta, verdicts, results):
    label = {"tuned": "滾動微調（前 90 日）", "zero90": "未微調（前 90 日）", "zero_long": "未微調（長上下文，前次實驗）"}
    head = "# Kronos 滾動微調：先訓練、後測試" + ("" if verdicts is not None else "（暫時結果）")
    lines = [head, "",
             f"暖身訓練用到 {meta['train_end']}、驗證到 {meta['val_end']}，之後每 5 個交易日更新一次；"
             f"測試期 {meta['test_start']} 起；資料到 {meta['data_last_date']}。12 個主要檢定以 BH 控制 FDR 10%。", ""]
    if verdicts is None:
        lines += [f"目前只有 {'、'.join(meta['models'])} 完成；以下只列原始 p 值，"
                  "通過與否要等兩個模型都完成、12 項一起做 BH 後才判定。", ""]

    def verdict(key):
        return "待判定" if verdicts is None else ("通過" if verdicts[key] else "未通過")
    for name, model in results.items():
        warm = "、".join(f"第 {w['epoch'] + 1} 輪驗證損失 {w['val_loss']:.4f}" for w in model["warmup"])
        lines += [f"## Kronos-{name}", "",
                  f"{model['pairs']:,} 組（{model['dates']} 天，{model['first']}～{model['last']}）；暖身：{warm}；"
                  f"滾動更新 {model['updates']} 次。", "",
                  "| 版本 | T+3 方向命中（同日隨機） | T+5 方向命中（同日隨機） | T+3 四價 ±2%（樸素） | T+5 四價 ±2%（樸素） | 收盤中位誤差 T+3／T+5 |",
                  "|---|---|---|---|---|---|"]
        for key in label:
            if key not in model["h3"]:
                continue
            a, b = model["h3"][key], model["h5"][key]
            lines.append(f"| {label[key]} | {_pct(a['direction']['p'])}（{_pct(a['direction']['q'])}） | "
                         f"{_pct(b['direction']['p'])}（{_pct(b['direction']['q'])}） | "
                         f"{_pct(a['all_four_2pct']['p'])}（{_pct(a['all_four_2pct']['q'])}） | "
                         f"{_pct(b['all_four_2pct']['p'])}（{_pct(b['all_four_2pct']['q'])}） | "
                         f"{_pct(a['close_median_err'])}／{_pct(b['close_median_err'])} |")
        lines.append("")
        for h in ko.HORIZONS:
            tuned, paired = model[f"h{h}"]["tuned"], model[f"h{h}"]["tuned_vs_zero90"]
            d, f = tuned["direction"], tuned["all_four_2pct"]
            ic = tuned["rank_ic"]
            lines.append(
                f"- T+{h}：微調版方向命中 {_pct(d['p'])}（95% 區間 {_pct(d['ci_lo'])}～{_pct(d['ci_hi'])}），"
                f"P1 {verdict(f'{name}-T+{h}-P1')}（p={d['pval']:.3g}）；"
                f"四價 ±2% 比樸素多 {100 * f['edge']:+.1f} 個百分點，"
                f"P2 {verdict(f'{name}-T+{h}-P2')}（p={f['pval_e']:.3g}）；"
                f"方向命中比未微調多 {100 * paired['edge']:+.1f} 個百分點"
                f"（95% 區間 {100 * paired['edge_lo']:+.1f}～{100 * paired['edge_hi']:+.1f}），"
                f"P3 {verdict(f'{name}-T+{h}-P3')}（p={paired['pval_e']:.3g}）；"
                f"每日排序相關 {ic['mean']:+.3f}（t={ic['t']:+.2f}）。")
        lines.append("")
    lines.append("說明：方向命中排除實際平盤；同日隨機基準＝當天預測上漲比例×實際上漲比例＋兩者下跌比例相乘；"
                 "樸素 K 棒：開＝收＝T 日收盤，高低＝近 20 日平均上下影距離；價格皆為還原價；"
                 "組合限 2021-12-01 起一直在市、沒有資料斷點的股票（與前次實驗相同）。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "zeroshot", "roll", "status", "ready", "evaluate"])
    parser.add_argument("--model", choices=list(ko.MODELS), default="mini")
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args()
    if args.mode == "roll":
        sys.exit(roll(args.model, max_minutes=args.max_minutes))
    if args.mode == "status":
        print(f"phase={_phase(args.model)}")
    elif args.mode == "ready":
        done = [_phase(m) == "done" for m in ko.MODELS]
        print("ready=" + str(all(done)).lower())
        print("any=" + str(any(done)).lower())
    elif args.mode == "zeroshot":
        zeroshot(args.model)
    elif args.mode == "smoke":
        smoke()
    else:
        evaluate()


if __name__ == "__main__":
    main()
