import gzip
import json
import random
import time
from pathlib import Path

import requests

from . import settings


class FetchError(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    pass


class Fetcher:
    def __init__(self, raw_dir=None, offline=False, deadline=None, log=print):
        self.raw_dir = Path(raw_dir or settings.RAW_DIR)
        self.offline = offline
        self.deadline = deadline
        self.log = log
        self.intervals = {"twse": settings.TWSE_INTERVAL, "tpex": settings.TPEX_INTERVAL}
        self.last = {}
        self.count = 0
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.6",
        })

    def path(self, key):
        return self.raw_dir / f"{key}.json.gz"

    def cached(self, key):
        path = self.path(key)
        if not path.exists():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)

    def store(self, key, obj):
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".part")
        with gzip.open(temp, "wt", encoding="utf-8") as handle:
            json.dump(obj, handle, ensure_ascii=False)
        temp.replace(path)

    def _pause(self, host):
        gap = self.intervals.get(host, 2.0)
        delay = self.last.get(host, 0.0) + gap - time.monotonic()
        if delay > 0:
            time.sleep(delay + random.uniform(0.0, 0.4))
        self.last[host] = time.monotonic()

    def _check_deadline(self):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise BudgetExhausted("time budget reached")

    def get(self, key, url, host, classify, final, refresh=False):
        if not refresh:
            obj = self.cached(key)
            if obj is not None:
                return obj
        if self.offline:
            return self.cached(key)
        self._check_deadline()
        wait = 15
        last_error = None
        for _ in range(settings.HTTP_RETRIES):
            self._pause(host)
            self.count += 1
            try:
                response = self.session.get(url, timeout=settings.HTTP_TIMEOUT)
                if response.status_code == 200:
                    obj = response.json()
                    status = classify(obj)
                    if status == "ok":
                        self.store(key, obj)
                        return obj
                    if status == "empty":
                        if final:
                            self.store(key, obj)
                        return obj
                    last_error = f"unexpected payload {str(obj)[:120]}"
                else:
                    last_error = f"HTTP {response.status_code}"
            except (requests.RequestException, ValueError) as exc:
                last_error = repr(exc)
            self.log(f"retry {key}: {last_error}; sleeping {wait}s")
            time.sleep(wait)
            wait = min(wait * 2, 600)
        raise FetchError(f"{url} failed: {last_error}")
