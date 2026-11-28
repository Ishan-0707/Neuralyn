from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic


class RequestDeadlineExceeded(TimeoutError):
    pass


_deadline: ContextVar[float | None] = ContextVar("neuralyn_request_deadline", default=None)


@contextmanager
def request_budget(seconds: float):
    token = _deadline.set(monotonic() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def seconds_remaining() -> float | None:
    deadline = _deadline.get()
    return None if deadline is None else deadline - monotonic()


def ensure_time_remaining() -> None:
    remaining = seconds_remaining()
    if remaining is not None and remaining <= 0:
        raise RequestDeadlineExceeded("The overall research request deadline was reached.")