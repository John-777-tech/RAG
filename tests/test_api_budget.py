from types import SimpleNamespace

import pytest

from rag_base.api_budget import RequestPacer, summary_request


def test_pacing_reserves_spaced_request_slots():
    now = [100.0]
    sleeps = []
    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds
    pacer = RequestPacer(120, clock=lambda: now[0], sleep=sleep)
    starts = []
    for _ in range(5):
        pacer.wait()
        starts.append(now[0])
    assert starts == [100, 100.5, 101, 101.5, 102]
    assert sleeps == [.5] * 4


def test_rate_limit_is_retried_and_auth_error_is_not():
    class APIError(Exception):
        def __init__(self, status):
            self.status_code = status
            self.response = SimpleNamespace(headers={"retry-after": "2"})
    calls, waits = [], []
    pacer = SimpleNamespace(wait=lambda: None)
    def call():
        calls.append(1)
        if len(calls) < 3:
            raise APIError(429)
        return "summary"
    assert summary_request(call, pacer=pacer, sleep=waits.append) == "summary"
    assert len(calls) == 3 and waits == [2, 2]
    with pytest.raises(APIError):
        summary_request(lambda: (_ for _ in ()).throw(APIError(401)), pacer=pacer, sleep=waits.append)
    assert waits == [2, 2]
