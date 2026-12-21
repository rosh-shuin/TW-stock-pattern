import json
from pathlib import Path

import pandas as pd

from . import settings

PANEL_COLUMNS = ["date", "code", "name", "market", "open", "high", "low", "close", "ref", "vol", "trades",
                 "bid_p", "bid_v", "ask_p", "ask_v", "event", "next_ref"]
EVENT_COLUMNS = ["date", "code", "ref"]
DISPOSAL_COLUMNS = ["market", "code", "name", "announced", "start", "end", "reason", "measure"]


def _read(path, columns, date_columns):
    if not Path(path).exists():
        return pd.DataFrame(columns=columns)
    frame = pd.read_parquet(path)
    for column in date_columns:
        frame[column] = pd.to_datetime(frame[column])
    return frame


def _write(frame, path, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    frame.reindex(columns=columns).to_parquet(temp, index=False)
    temp.replace(path)


def load_panel():
    return _read(settings.PANEL_FILE, PANEL_COLUMNS, ["date"])


def save_panel(frame):
    _write(frame, settings.PANEL_FILE, PANEL_COLUMNS)


def load_events():
    frame = _read(settings.EVENTS_FILE, EVENT_COLUMNS, ["date"])
    frame["date"] = frame["date"].dt.date if not frame.empty else frame["date"]
    return frame


def save_events(frame):
    _write(frame, settings.EVENTS_FILE, EVENT_COLUMNS)


def load_disposals():
    frame = _read(settings.DISPOSAL_FILE, DISPOSAL_COLUMNS, ["announced", "start", "end"])
    if not frame.empty:
        for column in ("announced", "start", "end"):
            frame[column] = frame[column].dt.date
    return frame


def save_disposals(frame):
    _write(frame, settings.DISPOSAL_FILE, DISPOSAL_COLUMNS)


def merge(old, new, keys, sort=None):
    frames = [frame for frame in (old, new) if frame is not None and not frame.empty]
    if not frames:
        return old
    merged = pd.concat(frames, ignore_index=True).drop_duplicates(keys, keep="last")
    return merged.sort_values(sort, kind="mergesort").reset_index(drop=True) if sort else merged.reset_index(drop=True)


def load_json(path, default):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    temp.replace(path)
