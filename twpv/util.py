import math
import re
from datetime import date, datetime, timedelta, timezone

from . import settings

_CODE = re.compile(r"^[1-9]\d{3}$")
_TAG = re.compile(r"<[^>]+>")
_ROC = re.compile(r"(\d{2,3})\D+(\d{1,2})\D+(\d{1,2})")
_PERIOD = re.compile(r"(\d{2,3})/(\d{1,2})/(\d{1,2})\s*[～~]\s*(\d{2,3})/(\d{1,2})/(\d{1,2})")
_LINK = re.compile(r"\(.*?\)\s*$")


def to_float(value):
    if value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = _TAG.sub("", str(value)).strip().replace(",", "")
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def to_int(value):
    number = to_float(value)
    return 0 if math.isnan(number) else int(round(number))


def change_sign(value):
    text = _TAG.sub("", str(value or "")).strip().upper()
    if "X" in text:
        return None
    if "-" in text:
        return -1.0
    if "+" in text:
        return 1.0
    return 0.0


def roc_date(value):
    match = _ROC.search(str(value or ""))
    if not match:
        return None
    year, month, day = (int(part) for part in match.groups())
    return date(year + 1911, month, day)


def roc_period(value):
    match = _PERIOD.search(str(value or ""))
    if not match:
        return None, None
    y1, m1, d1, y2, m2, d2 = (int(part) for part in match.groups())
    return date(y1 + 1911, m1, d1), date(y2 + 1911, m2, d2)


def clean_name(value):
    return _LINK.sub("", _TAG.sub("", str(value or ""))).strip()


def norm_field(value):
    text = str(value or "").replace("<br>", "")
    text = re.sub(r"\(.*?\)", "", text)
    return re.sub(r"\s+", "", text)


def in_universe(code, name=""):
    return bool(_CODE.match(str(code).strip())) and "DR" not in str(name).upper()


def ymd(day):
    return day.strftime("%Y%m%d")


def slash(day):
    return day.strftime("%Y/%m/%d")


def parse_day(value):
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def taipei_now():
    return datetime.now(timezone.utc) + timedelta(hours=settings.TZ_OFFSET_HOURS)


def is_final(day, now=None):
    now = now or taipei_now()
    today = now.date()
    if day < today:
        return True
    return day == today and now.hour >= settings.READY_HOUR


def month_ranges(start, end):
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        nxt = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)
        yield max(cursor, start), min(nxt - timedelta(days=1), end)
        cursor = nxt


def field_map(fields):
    return {norm_field(name): index for index, name in enumerate(fields or [])}
