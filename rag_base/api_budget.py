"""Process-wide request pacing and bounded retry for summary API calls."""
from __future__ import annotations

import os
import threading
import time


class RequestPacer:
    def __init__(self, rpm, *, clock=time.monotonic, sleep=time.sleep):
        if rpm <= 0:
            raise ValueError("API RPM must be positive")
        self.interval = 60.0 / rpm
        self.clock, self.sleep = clock, sleep
        self.next_slot = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = self.clock()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        if slot > now:
            self.sleep(slot - now)


_PACERS = {}
_LOCK = threading.Lock()


def summary_request(call, *, attempts=8, pacer=None, sleep=time.sleep):
    if pacer is None:
        rpm = int(os.getenv("BRIDGE_API_RPM", "540"))
        with _LOCK:
            pacer = _PACERS.setdefault(rpm, RequestPacer(rpm))
    for attempt in range(attempts):
        pacer.wait()
        try:
            return call()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            retryable = status in (408, 409, 429) or (isinstance(status, int) and 500 <= status < 600)
            retryable |= type(exc).__name__ in {"APITimeoutError", "APIConnectionError"}
            if not retryable or attempt == attempts - 1:
                raise
            delay = min(2 ** attempt, 30)
            headers = getattr(getattr(exc, "response", None), "headers", {})
            try:
                delay = max(delay, min(float(headers.get("retry-after", 0)), 30))
            except (ValueError, TypeError):
                pass
            print(f"Summary API transient status={status}; retry {attempt + 1}/{attempts - 1} after {delay}s", flush=True)
            sleep(delay)
