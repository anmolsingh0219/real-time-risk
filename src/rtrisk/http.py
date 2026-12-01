"""Small throttled HTTP client with retries."""
from __future__ import annotations

import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class Client:
    def __init__(self, base_url: str, headers: dict | None = None,
                 min_interval: float = 0.1, timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.min_interval = min_interval
        self.timeout = timeout
        self._last = 0.0
        self.session = requests.Session()
        retry = Retry(total=4, backoff_factor=1.0,
                      status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), respect_retry_after_header=True)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.headers.update({"Accept": "application/json",
                                     "User-Agent": "rtrisk-collector/0.1"})
        if headers:
            self.session.headers.update(headers)

    def get(self, path: str, **params) -> dict:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        resp = self.session.get(f"{self.base_url}/{path.lstrip('/')}",
                                params={k: v for k, v in params.items() if v is not None},
                                timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()
