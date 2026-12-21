import json
from pathlib import Path

import pandas as pd

from . import settings
from .build import PANEL_COLUMNS
from .sources import DISPOSAL_COLUMNS

EVENT_COLUMNS = ["date", "code", "ref", "kind"]


def _read(path, columns):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=columns)
    return pd.read_parquet(path)


def _write(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    frame.to_parquet(temp, index=False)
    temp.replace(path)


def load_panel(path=None):
    frame = _read(path or settings.PANEL_FILE, PANEL_COLUMNS)
    if not frame.empty:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def save_panel(frame, path=None):
    _write(frame.reindex(columns=PANEL_COLUMNS), path or settings.PANEL_FILE)


def merge_panel(panel, frames):
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return panel
    merged = pd.concat([panel] + frames, ignore_index=True) if not panel.empty else pd.concat(frames, ignore_index=True)
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.drop_duplicates(["date", "code"], keep="last")
    return merged.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def load_events(path=None):
    frame = _read(path or settings.EVENTS_FILE, EVENT_COLUMNS)
    if not frame.empty:
        frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return frame


def save_events(frame, path=None):
    _write(frame.reindex(columns=EVENT_COLUMNS), path or settings.EVENTS_FILE)


def load_disposals(path=None):
    frame = _read(path or settings.DISPOSAL_FILE, DISPOSAL_COLUMNS)
    for column in ("announced", "start", "end"):
        if column in frame and not frame.empty:
            frame[column] = pd.to_datetime(frame[column]).dt.date
    return frame


def save_disposals(frame, path=None):
    _write(frame.reindex(columns=DISPOSAL_COLUMNS), path or settings.DISPOSAL_FILE)


def merge_unique(old, new, keys):
    if old is None or old.empty:
        return new.drop_duplicates(keys).reset_index(drop=True)
    if new is None or new.empty:
        return old
    return pd.concat([old, new], ignore_index=True).drop_duplicates(keys, keep="last").reset_index(drop=True)


def load_json(path, default):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    temp.replace(path)
