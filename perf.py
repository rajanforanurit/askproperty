"""Request timing, kept in memory and shown on /health, so slow answers can be traced to a step.

Every tracked request records how long each step took (understanding the question, running the search,
loading figures...). Requests still running show the step they are on and for how long, which is what tells
you where a "never finishes" request is stuck. No question text or data is kept: only step names and times.
"""
import collections
import threading
import time
from datetime import datetime, timezone
from typing import Optional

_lock = threading.Lock()
_recent = collections.deque(maxlen=25)
_in_flight: dict = {}
_local = threading.local()
PROCESS_STARTED = time.time()
startup_ms: dict = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Track:
    def __init__(self, kind: str):
        self.kind = kind
        self.id = f"{kind}-{time.time_ns()}"
        self.started = time.perf_counter()
        self.step_started = self.started
        self.step_name = "start"
        self.steps: dict = {}
        self.info: dict = {}

    def step(self, name: str) -> None:
        now = time.perf_counter()
        self.steps[self.step_name] = self.steps.get(self.step_name, 0) + round((now - self.step_started) * 1000)
        self.step_name, self.step_started = name, now
        with _lock:
            if self.id in _in_flight:
                _in_flight[self.id]["step"] = name
                _in_flight[self.id]["step_started"] = now

    def __enter__(self):
        with _lock:
            _in_flight[self.id] = {"kind": self.kind, "step": self.step_name, "started": self.started,
                                   "step_started": self.started, "at": _now_iso()}
        _local.track = self
        return self

    def __exit__(self, exc_type, exc, tb):
        self.step("end")
        self.steps.pop("end", None)
        total = round((time.perf_counter() - self.started) * 1000)
        entry = {"kind": self.kind, "at": _now_iso(), "total_ms": total, "steps_ms": self.steps,
                 "status": "error" if exc_type else "ok", **self.info}
        if exc_type is not None:
            entry["error"] = getattr(exc, "detail", None) and str(getattr(exc, "detail"))[:120] or exc_type.__name__
        slowest = max(self.steps.items(), key=lambda kv: kv[1]) if self.steps else None
        if slowest:
            entry["slowest_step"] = slowest[0]
        with _lock:
            _in_flight.pop(self.id, None)
            _recent.appendleft(entry)
        _local.track = None
        return False


def step(name: str) -> None:
    """Mark the start of a step in the request running on this thread (no-op outside a tracked request)."""
    track: Optional[Track] = getattr(_local, "track", None)
    if track is not None:
        track.step(name)


def note(**info) -> None:
    track: Optional[Track] = getattr(_local, "track", None)
    if track is not None:
        track.info.update(info)


def snapshot() -> dict:
    now = time.perf_counter()
    with _lock:
        in_flight = [
            {"kind": v["kind"], "since": v["at"], "elapsed_ms": round((now - v["started"]) * 1000),
             "current_step": v["step"], "step_elapsed_ms": round((now - v["step_started"]) * 1000)}
            for v in _in_flight.values()
        ]
        recent = list(_recent)
    return {
        "process_started_at": datetime.fromtimestamp(PROCESS_STARTED, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "uptime_seconds": round(time.time() - PROCESS_STARTED),
        "startup_ms": startup_ms,
        "in_flight": in_flight,
        "recent": recent,
    }
