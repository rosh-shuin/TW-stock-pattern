import random
import threading
import time

import requests

from . import settings

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.6",
}
INTERVALS = {"twse": settings.TWSE_INTERVAL, "tpex": settings.TPEX_INTERVAL}


class FetchError(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    pass


class Fetcher:
    def __init__(self, deadline=None, log=print):
        self.deadline = deadline
        self.log = log
        self.sessions = {}
        self.last = {}
        self.count = 0
        self.lock = threading.Lock()

    def _session(self, host):
        if host not in self.sessions:
            session = requests.Session()
            session.headers.update(HEADERS)
            self.sessions[host] = session
        return self.sessions[host]

    def _pause(self, host):
        delay = self.last.get(host, 0.0) + INTERVALS[host] - time.monotonic()
        if delay > 0:
            time.sleep(delay + random.uniform(0.0, 0.3))
        self.last[host] = time.monotonic()

    def get(self, url, host, accept):
        wait, error = 15, None
        for _ in range(settings.HTTP_RETRIES):
            if self.deadline is not None and time.monotonic() > self.deadline:
                raise BudgetExhausted("time budget reached")
            self._pause(host)
            with self.lock:
                self.count += 1
            try:
                response = self._session(host).get(url, timeout=settings.HTTP_TIMEOUT)
                if response.status_code == 200:
                    obj = response.json()
                    if accept(obj):
                        return obj
                    error = f"unexpected payload {str(obj)[:120]}"
                else:
                    error = f"HTTP {response.status_code}"
            except (requests.RequestException, ValueError) as exc:
                error = repr(exc)
            self.log(f"retry {url}: {error}; sleeping {wait}s")
            time.sleep(wait)
            wait = min(wait * 2, 600)
        raise FetchError(f"{url} failed: {error}")
