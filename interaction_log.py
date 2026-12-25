"""Records every question and its answer in MongoDB, in the background.

InteractionMiddleware watches the endpoints that answer a question. When the answer has been sent, the raw request
and response are put on a queue and a single background thread turns them into one document and stores it. The user
never waits for this, and nothing that goes wrong here can change or break an answer.

Code that runs while a question is being answered can add technical details to its record with note(), note_model()
and capture_error(). They do nothing outside a recorded request.
"""
import contextvars
import gzip
import hashlib
import json
import logging
import math
import os
import queue
import re
import threading
import time
import traceback
import uuid
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Optional
from urllib.parse import parse_qs, unquote

import bson

import errors
import mongo_store
from config import settings

logger = logging.getLogger(__name__)

APP_VERSION = ""  # set by main

_QUEUE_MAX_ITEMS = 1000
_QUEUE_MAX_BYTES = 128 * 1024 * 1024
_REQUEST_BODY_MAX = 2 * 1024 * 1024
_COMPRESSED_MAX = 12 * 1024 * 1024  # a MongoDB document may not exceed 16 MB
_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_NEARBY = re.compile(r"^/properties/[^/]+/compare-with-nearest/?$")

_trace: contextvars.ContextVar = contextvars.ContextVar("interaction_trace", default=None)
_queue: "queue.Queue" = queue.Queue(maxsize=_QUEUE_MAX_ITEMS)
_queued_bytes = 0
_queued_lock = threading.Lock()
_worker: Optional[threading.Thread] = None
_stopping = threading.Event()
_spool_from = float("inf")  # while stopping: from this moment, records go to disk instead of MongoDB
_dropped = 0
# Extra work for the background thread, run every 30 seconds while MongoDB is reachable.
background_tasks: list = []


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------- Details added while a question is being answered ----------

def note(**info) -> None:
    trace = _trace.get()
    if trace is not None:
        trace["info"].update(info)


def note_model(**info) -> None:
    """Details of the AI model call. raw_response is a list: a repaired answer has two."""
    trace = _trace.get()
    if trace is None:
        return
    raw = info.pop("raw_response", None)
    if raw is not None:
        trace["model"].setdefault("raw_responses", []).append(str(raw))
    trace["model"].update(info)


def capture_error(error: BaseException) -> None:
    """The first error of a request is its cause; later ones are the wrappers shown to the user."""
    trace = _trace.get()
    if trace is not None and trace["error"] is None:
        trace["error"] = _describe(error)


def reference() -> Optional[str]:
    """Short id shown to the user with an unexpected error. It is the start of the record's request_id."""
    trace = _trace.get()
    return trace["request_id"][:8] if trace is not None else None


def _describe(error: BaseException) -> dict:
    detail = getattr(error, "detail", None)
    message = detail.get("message") if isinstance(detail, dict) else detail if isinstance(detail, str) else str(error)
    cause = error.__cause__ or error.__context__
    lines = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    return {
        "type": type(error).__name__,
        "message": mongo_store.redact(message or type(error).__name__)[:4000],
        "cause": {"type": type(cause).__name__, "message": mongo_store.redact(cause)[:4000]} if cause else None,
        "traceback": mongo_store.redact(lines)[-12000:],
    }


# ---------- Middleware ----------

def _kind(scope) -> Optional[str]:
    method, path = scope.get("method"), scope.get("path") or ""
    if method == "POST" and path.rstrip("/") == "/ask-ai":
        return "ask"
    if method == "GET" and path.rstrip("/") == "/properties/in-area":
        return "area"
    if method == "GET" and _NEARBY.match(path):
        return "nearby"
    return None


def _header(headers: dict, name: str, limit: int) -> Optional[str]:
    # The visual percent-encodes these values, because HTTP headers cannot carry every character of a name.
    raw = headers.get(name.encode("latin-1"))
    return (unquote(raw.decode("latin-1")).strip()[:limit] or None) if raw else None


def identity(headers) -> dict:
    """Who asked and in which conversation, from raw ASGI headers."""
    values = {k.lower(): v for k, v in headers}
    return {"user_id": _header(values, "x-user-id", 320), "session_id": _header(values, "x-session-id", 64)}


class InteractionMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = _kind(scope) if scope["type"] == "http" and mongo_store.configured() else None
        if kind is None:
            return await self.app(scope, receive, send)

        headers = {k.lower(): v for k, v in scope.get("headers") or []}
        given = _header(headers, "x-interaction-id", 64)
        rid = given if given and _ID.match(given) else uuid.uuid4().hex
        trace = {"request_id": rid, "attempt_id": uuid.uuid4().hex, "info": {}, "model": {}, "error": None}
        _trace.set(trace)
        # For the handler of unexpected errors, which runs outside this middleware.
        scope.setdefault("state", {})["interaction_reference"] = rid[:8]
        requested_at, started = _now(), time.perf_counter()
        request_parts, response_parts = [], []
        seen = {"status": None, "request_bytes": 0}

        async def watch_receive():
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body") or b""
                if seen["request_bytes"] < _REQUEST_BODY_MAX:
                    request_parts.append(body)
                seen["request_bytes"] += len(body)
            return message

        async def watch_send(message):
            if message["type"] == "http.response.start":
                seen["status"] = message["status"]
                message = {**message, "headers": [*(message.get("headers") or []), (b"x-interaction-id", rid.encode())]}
            elif message["type"] == "http.response.body":
                response_parts.append(message.get("body") or b"")
            await send(message)

        failure: Optional[BaseException] = None
        try:
            await self.app(scope, watch_receive, watch_send)
        except BaseException as e:
            failure = e
            raise
        finally:
            try:
                if failure is not None:
                    capture_error(failure)
                if seen["status"] != 401:  # a wrong secret key is not a question from a user of the visual
                    _enqueue("request", {
                        "trace": trace, "kind": kind, "method": scope["method"], "path": scope["path"],
                        "query_string": scope.get("query_string") or b"",
                        "user_query": _header(headers, "x-user-query", 4000), **identity(headers.items()),
                        "body": b"".join(request_parts), "response": b"".join(response_parts),
                        "http_status": seen["status"], "unhandled": failure,
                        "requested_at": requested_at, "completed_at": _now(),
                        "processing_ms": round((time.perf_counter() - started) * 1000, 1),
                    }, sum(map(len, request_parts)) + sum(map(len, response_parts)))
            except Exception:
                logger.exception("Interaction %s could not be queued for logging", rid)


def log_client(payload: dict, who: dict) -> bool:
    """A question that never reached, or never got an answer from, the backend, reported by the visual."""
    if not mongo_store.configured():
        return False
    return _enqueue("client", {**payload, **who, "received_at": _now(), "attempt_id": uuid.uuid4().hex}, 0)


# ---------- Queue and background thread ----------

def _enqueue(what: str, item: dict, size: int) -> bool:
    global _queued_bytes, _dropped
    start()
    with _queued_lock:
        full = _queued_bytes + size > _QUEUE_MAX_BYTES
        if not full:
            _queued_bytes += size
    if not full:
        try:
            _queue.put_nowait((what, item, size))
            return True
        except queue.Full:
            with _queued_lock:
                _queued_bytes -= size
    _dropped += 1
    logger.error("Interaction log queue is full: a record was dropped (%d so far)", _dropped)
    return False


def start() -> None:
    global _worker
    if not mongo_store.configured() or _stopping.is_set():
        return
    with _queued_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run, name="interaction-log", daemon=True)
            _worker.start()


def _run() -> None:
    global _queued_bytes
    next_replay = 0.0
    while True:
        if time.monotonic() >= next_replay:
            # Also makes the first connection right after startup, so a wrong setting shows in the log at once.
            try:
                mongo_store._ensure_ready()
                mongo_store.replay_spool()
                for task in background_tasks:
                    task()
            except Exception:
                pass  # recorded by mongo_store
            next_replay = time.monotonic() + 30
        try:
            job = _queue.get(timeout=5)
        except queue.Empty:
            continue
        if job is None:
            _queue.task_done()
            return
        what, item, size = job
        try:
            _store(_from_request(item) if what == "request" else _from_client(item))
        except Exception:
            logger.exception("Interaction could not be logged")
        finally:
            with _queued_lock:
                _queued_bytes -= size
            _queue.task_done()


def stop(drain_seconds: float = 2.0, timeout: float = 10.0) -> None:
    """Nothing queued is lost when the process ends: write to MongoDB for a moment, then keep the rest on disk
    (Azure allows only a few seconds for a stop). The next start writes those records."""
    global _spool_from
    _spool_from = time.monotonic() + drain_seconds
    _stopping.set()
    if _worker is not None and _worker.is_alive():
        try:
            _queue.put(None, timeout=1)
            _worker.join(timeout)
        except queue.Full:
            pass
    mongo_store.close()


def status() -> dict:
    return {**mongo_store.status(), "queued": _queue.qsize(), "dropped": _dropped}


def _store(record: dict) -> None:
    if time.monotonic() >= _spool_from and mongo_store.spool(mongo_store.INTERACTIONS, record):
        return
    result = mongo_store.write_or_spool(mongo_store.INTERACTIONS, record)
    if result != "rejected":
        return
    # MongoDB refused the document. Keep the question, the outcome and the error without the bulky parts.
    doc = record["doc"]
    for key in ("response", "response_gzip", "request", "model"):
        doc.pop(key, None)
    doc["log_warning"] = "The response could not be stored: " + str((mongo_store._state["last_error"] or {}).get("message"))[:400]
    if mongo_store.write_or_spool(mongo_store.INTERACTIONS, record) in ("rejected", "lost"):
        logger.error("Interaction %s was not stored", doc["request_id"])


# ---------- Building the documents ----------

def bson_safe(value: Any, depth: int = 0) -> Any:
    """A copy MongoDB accepts: string keys, no NaN, no numpy or pandas types, no integers beyond 64 bits."""
    if value is None or isinstance(value, (bool, bytes)):
        return value
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, int):
        return value if -(2 ** 63) <= value < 2 ** 63 else str(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, datetime):
        return value if value == value else None  # pandas NaT
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if isinstance(value, Decimal):
        return float(value) if value.is_finite() else None
    if depth > 60:
        return str(value)[:1000]
    if isinstance(value, dict):
        # "." and a leading "$" have a meaning in MongoDB field names.
        return {
            re.sub(r"^\$", "\uff04", str(k).replace("\x00", "").replace(".", "\uff0e")): bson_safe(v, depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [bson_safe(v, depth + 1) for v in value]
    if hasattr(value, "tolist"):  # numpy scalar or array
        return bson_safe(value.tolist(), depth + 1)
    return str(value)


def from_bson(value: Any) -> Any:
    """The inverse of bson_safe for data that came from JSON: field names get their original spelling back."""
    if isinstance(value, dict):
        return {re.sub(r"^\uff04", "$", k).replace("\uff0e", "."): from_bson(v) for k, v in value.items()}
    if isinstance(value, list):
        return [from_bson(v) for v in value]
    return value


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw) if raw else None
    except ValueError:
        return raw.decode("utf-8", "replace")


def _response_fields(response: Any) -> dict:
    """The complete response: readable when it is small enough, otherwise gzip-compressed beside a summary."""
    safe = bson_safe(response)
    if len(bson.encode({"r": safe})) <= settings.INTERACTION_INLINE_MAX_KB * 1024:
        return {"response": safe}
    packed = gzip.compress(json.dumps(response, ensure_ascii=False, default=str).encode("utf-8", "replace"))
    summary = {}
    if isinstance(safe, dict):
        summary = {k: safe[k] for k in ("intent", "code", "message", "task", "warnings", "selection") if k in safe}
        if len(bson.encode({"r": summary})) > settings.INTERACTION_INLINE_MAX_KB * 1024:
            summary = {}
    if len(packed) > _COMPRESSED_MAX:
        return {"response": {**summary, "note": "The response was too large to store."}}
    return {"response": {**summary, "note": "Complete response (gzip JSON) in response_gzip."}, "response_gzip": packed}


def _expiry() -> dict:
    days = settings.INTERACTION_RETENTION_DAYS
    return {"expires_at": _now() + timedelta(days=days)} if days > 0 else {}


def _environment() -> dict:
    return {"app_version": APP_VERSION, "host": os.getenv("WEBSITE_INSTANCE_ID", os.getenv("HOSTNAME", ""))[:64],
            "site": os.getenv("WEBSITE_SITE_NAME"), "pid": os.getpid()}


def _attempt(doc: dict, item: dict) -> dict:
    error = doc["error"] or {}
    return {
        "attempt_id": item["attempt_id"], "source": doc["source"], "kind": doc["kind"], "status": doc["status"],
        "requested_at": doc["requested_at"], "processing_ms": doc["processing_ms"], "http_status": doc["http_status"],
        "error_code": error.get("code"), "error_message": error.get("message"),
    }


def _from_request(item: dict) -> dict:
    trace, http_status, unhandled = item["trace"], item["http_status"], item["unhandled"]
    body, response = _json(item["body"]), _json(item["response"])
    if isinstance(unhandled, Exception) and http_status is None:
        # The generic error page is produced after this point; store the same answer the user is given.
        http_status, code = errors.classify_exception(unhandled)
        response = {"detail": {"code": code, "message": errors.DEFAULT_MESSAGES[code], "request_id": trace["request_id"][:8]}}

    params = {k: v[0] if len(v) == 1 else v for k, v in parse_qs(item["query_string"].decode("latin-1")).items()}
    query = item["user_query"]
    if item["kind"] == "ask":
        query = body.get("query") if isinstance(body, dict) else None
    elif query is None and params.get("name"):
        query = f"Properties in {params['name']}"

    ok = http_status is not None and http_status < 400 and unhandled is None
    error = None
    if not ok:
        detail = response.get("detail") if isinstance(response, dict) else None
        shown = detail if isinstance(detail, dict) else {}
        found = trace["error"] or {}
        error = {
            "code": shown.get("code"),
            "message": found.get("message") or shown.get("message") or "The request ended without a response.",
            "message_shown_to_user": shown.get("message"),
            "type": found.get("type"), "cause": found.get("cause"), "traceback": found.get("traceback"),
            "failed_step": trace["info"].get("failed_step"), "http_status": http_status,
            # What the AI provider itself answered (status and message).
            "ai_provider": trace["model"].get("error"),
        }
    request = {"method": item["method"], "path": item["path"], "params": params or None}
    if isinstance(body, dict):
        request["body"] = {k: v for k, v in body.items() if k != "query"}
    doc = {
        "request_id": trace["request_id"], "kind": item["kind"], "source": "backend",
        "user_query": query if isinstance(query, str) else None,
        "user_id": item["user_id"], "session_id": item["session_id"],
        "status": "success" if ok else "failed",
        "result_code": (response.get("code") or "answered") if ok and isinstance(response, dict) else None,
        "message": response.get("message") if isinstance(response, dict) else None,
        "error": error,
        "model": {"name": settings.ASK_AI_MODEL_NAME or None, **trace["model"]} if item["kind"] == "ask" else None,
        "request": request, "http_status": http_status,
        "requested_at": item["requested_at"], "completed_at": item["completed_at"],
        "processing_ms": item["processing_ms"], "steps_ms": trace["info"].get("steps_ms"),
        "environment": _environment(), **_expiry(),
    }
    doc = {**bson_safe(doc), "response_gzip": None, **_response_fields(response)}
    return {"doc": doc, "attempt": bson_safe(_attempt(doc, {"attempt_id": trace["attempt_id"]}))}


def _from_client(item: dict) -> dict:
    ms = item.get("processing_ms")
    ended = item["received_at"] - timedelta(milliseconds=item.get("age_ms") or 0)
    ok = item["status"] == "success"
    given = item.get("error") or {}
    error = None if ok else {
        "code": given.get("code") or "client_error",
        "message": mongo_store.redact(given.get("message") or "The request failed in the visual.")[:4000],
        "type": given.get("type"), "http_status": None,
    }
    doc = {
        "request_id": item["request_id"], "kind": item["kind"], "source": "client", "answered_by": item.get("answered_by"),
        "user_query": item["query"], "user_id": item["user_id"], "session_id": item["session_id"],
        "status": item["status"], "result_code": "answered" if ok else None,
        "message": item.get("message"), "error": error, "http_status": None,
        "requested_at": ended - timedelta(milliseconds=ms or 0), "completed_at": ended,
        "processing_ms": ms, "environment": _environment(), **_expiry(),
    }
    if error:
        doc["client_error"] = error
    if item.get("cached_request_id"):
        doc["cached_request_id"] = item["cached_request_id"]
    doc = {**bson_safe(doc), **_response_fields(item.get("response") or {"message": item.get("message")})}
    return {"doc": doc, "attempt": bson_safe(_attempt(doc, item))}


# ---------- Save button ----------

def save_response(payload: dict) -> Optional[str]:
    """Store a saved response now, because the user is waiting to hear that it was saved. None = not configured."""
    if not mongo_store.configured():
        return None
    start()
    return mongo_store.write_or_spool(mongo_store.SAVED, {"doc": saved_document(payload)})


def saved_document(payload: dict, saved_at: Optional[datetime] = None, key: Optional[str] = None) -> dict:
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    entry, session = meta.get("entry_id"), payload.get("session_id")
    if entry and session:
        # The same answer saved again (for example after another selection) updates its record.
        key = hashlib.sha256(f"{payload.get('user_id')}|{session}|{entry}".encode("utf-8", "replace")).hexdigest()[:32]
    else:
        key = key or uuid.uuid4().hex
    doc = {
        "_id": key, "user_id": payload.get("user_id"), "session_id": session, "entry_id": entry,
        "user_query": payload.get("query"), "metadata": meta, "saved_at": saved_at or _now(),
    }
    return {**bson_safe(doc), "response_gzip": None, **_response_fields(payload.get("response"))}
