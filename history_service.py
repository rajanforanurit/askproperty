"""Conversation history and saved responses, kept per user on the App Service's persistent disk.

Layout under HISTORY_DIR:
    <user hash>/index.json             summaries of the user's conversations, newest first
    <user hash>/<conversation id>.json one conversation (questions, answers, selection state)
    <user hash>/saved.jsonl            every response the user saved with the Save button

The user is identified by the "User Name" field of the Power BI visual. Only a hash of it is used on disk.
Writes go to a temporary file first and are then renamed, so a reader never sees half a file.
"""
import hashlib
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from typing import Optional

from config import settings

logger = logging.getLogger(__name__)

_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
_locks: dict = {}
_locks_guard = threading.Lock()
SUMMARY_FIELDS = ("id", "title", "updated_at", "question_count", "saved_count", "questions")


class HistoryError(ValueError):
    """A request the history store refuses (bad id, too large, unknown conversation)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def history_dir() -> str:
    configured = settings.HISTORY_DIR
    if configured:
        return configured
    # Azure App Service (Linux) keeps /home across restarts and shares it between instances.
    if os.path.isdir("/home/site"):
        return "/home/data/askhighmark/history"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "history")


def _user_key(user_id: str) -> str:
    text = (user_id or "").strip().lower()
    if not text:
        raise HistoryError("invalid_request", "A user is required to keep history.")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _user_dir(user_id: str, create: bool = False) -> str:
    path = os.path.join(history_dir(), _user_key(user_id))
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def _lock(user_id: str) -> threading.Lock:
    key = _user_key(user_id)
    with _locks_guard:
        if key not in _locks:
            _locks[key] = threading.Lock()
        return _locks[key]


def _check_id(conversation_id: str) -> str:
    value = str(conversation_id or "").strip()
    if not _ID.match(value):
        raise HistoryError("invalid_request", "Conversation id must be 6-64 letters, digits, '-' or '_'.")
    return value


def _write_json(path: str, data) -> None:
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), default=str)
    os.replace(tmp, path)


def _read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summary(record: dict) -> dict:
    out = {k: record.get(k) for k in SUMMARY_FIELDS}
    out["title"] = str(out.get("title") or "Conversation")[:300]
    out["questions"] = [str(q)[:300] for q in (out.get("questions") or [])][:6]
    out["question_count"] = int(out.get("question_count") or 0)
    out["saved_count"] = int(out.get("saved_count") or 0)
    return out


def _rebuild_index(folder: str) -> list:
    items = []
    for name in os.listdir(folder):
        if not name.endswith(".json") or name == "index.json":
            continue
        try:
            items.append(_summary(_read_json(os.path.join(folder, name))))
        except Exception:
            logger.warning("History: skipping unreadable file %s", name)
    items.sort(key=lambda i: str(i.get("updated_at") or ""), reverse=True)
    return items


def _load_index(folder: str) -> list:
    path = os.path.join(folder, "index.json")
    if os.path.exists(path):
        try:
            data = _read_json(path)
            if isinstance(data, list):
                return data
        except Exception:
            logger.warning("History: index unreadable, rebuilding")
    return _rebuild_index(folder) if os.path.isdir(folder) else []


def list_conversations(user_id: str) -> list:
    folder = _user_dir(user_id)
    if not os.path.isdir(folder):
        return []
    with _lock(user_id):
        index = _load_index(folder)
        # Several workers may write at once; if the index lost track of a file, rebuild it from the files.
        files = sum(1 for n in os.listdir(folder) if n.endswith(".json") and n != "index.json")
        if files != len(index):
            index = _rebuild_index(folder)[: settings.HISTORY_MAX_CONVERSATIONS]
            _write_json(os.path.join(folder, "index.json"), index)
        return index


def get_conversation(user_id: str, conversation_id: str) -> dict:
    cid = _check_id(conversation_id)
    path = os.path.join(_user_dir(user_id), f"{cid}.json")
    if not os.path.exists(path):
        raise HistoryError("not_found", "That conversation is no longer in your history.")
    return _read_json(path)


def save_conversation(user_id: str, record: dict) -> dict:
    cid = _check_id(record.get("id"))
    stored = {
        "id": cid,
        "title": str(record.get("title") or "Conversation")[:300],
        "updated_at": _now(),
        "question_count": int(record.get("question_count") or 0),
        "saved_count": int(record.get("saved_count") or 0),
        "questions": [str(q)[:300] for q in (record.get("questions") or [])][:6],
        "entries": record.get("entries") or [],
        "active_id": record.get("active_id"),
        "context": record.get("context"),
    }
    body = json.dumps(stored, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(body.encode("utf-8")) > settings.HISTORY_MAX_BYTES:
        raise HistoryError("too_large", "This conversation is too large to keep in the history.")
    with _lock(user_id):
        folder = _user_dir(user_id, create=True)
        _write_json(os.path.join(folder, f"{cid}.json"), stored)
        index = [i for i in _load_index(folder) if i.get("id") != cid]
        index.insert(0, _summary(stored))
        keep, drop = index[: settings.HISTORY_MAX_CONVERSATIONS], index[settings.HISTORY_MAX_CONVERSATIONS:]
        for old in drop:
            try:
                os.remove(os.path.join(folder, f"{_check_id(old.get('id'))}.json"))
            except (OSError, HistoryError):
                pass
        _write_json(os.path.join(folder, "index.json"), keep)
    return _summary(stored)


def delete_conversation(user_id: str, conversation_id: str) -> bool:
    cid = _check_id(conversation_id)
    folder = _user_dir(user_id)
    if not os.path.isdir(folder):
        return False
    with _lock(user_id):
        path = os.path.join(folder, f"{cid}.json")
        existed = os.path.exists(path)
        if existed:
            os.remove(path)
        index = [i for i in _load_index(folder) if i.get("id") != cid]
        _write_json(os.path.join(folder, "index.json"), index)
    return existed


def store_saved_response(user_id: Optional[str], payload: dict) -> bool:
    """Append a saved response to the user's saved.jsonl (anonymous saves go to a shared file)."""
    try:
        folder = _user_dir(user_id or "anonymous", create=True)
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with _lock(user_id or "anonymous"):
            with open(os.path.join(folder, "saved.jsonl"), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        return True
    except Exception:
        logger.exception("Storing a saved response failed")
        return False


def status() -> dict:
    folder = history_dir()
    try:
        os.makedirs(folder, exist_ok=True)
        probe = os.path.join(folder, ".write-test")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        writable = True
    except OSError:
        writable = False
    return {"history_dir": folder, "history_writable": writable}
