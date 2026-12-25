"""Conversation history (the History tab), kept per user in the MongoDB collection "conversations".

History files written by earlier versions, and saved responses in saved.jsonl, are imported automatically (see
import_files) and then moved to "<HISTORY_DIR>-imported". Only when MONGODB_URI is not set does this module still
keep everything in files, so nothing is lost; those files are imported as soon as MongoDB is configured.

Layout of the files under HISTORY_DIR:
    <user hash>/index.json             summaries of the user's conversations, newest first
    <user hash>/<conversation id>.json one conversation (questions, answers, selection state)
    <user hash>/saved.jsonl            every response the user saved with the Save button

The user is identified by the "User Name" field of the Power BI visual. Only a hash of it is used on disk.
Writes go to a temporary file first and are then renamed, so a reader never sees half a file.
"""
import gzip
import hashlib
import json
import logging
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from typing import Optional

import bson

import interaction_log
import mongo_store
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


class HistoryUnavailable(OSError):
    """The history database cannot be reached or refused the write."""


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
    if mongo_store.configured():
        return _mongo_list(user_id)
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
    if mongo_store.configured():
        return _mongo_get(user_id, conversation_id)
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
    if mongo_store.configured():
        doc = _document(_user_key(user_id), user_id, stored, datetime.now(timezone.utc))
        if mongo_store.write_or_spool(mongo_store.CONVERSATIONS, {"doc": doc}) not in ("stored", "spooled"):
            raise HistoryUnavailable("The conversation was not stored.")
        return _summary(stored)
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
    if mongo_store.configured():
        return _mongo_delete(user_id, conversation_id)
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
    """Without MongoDB only: append a saved response to the user's saved.jsonl (anonymous saves share a file)."""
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


# ---------- MongoDB ----------

_TOMBSTONE_DAYS = 30


def _document(user_key: str, user_id: Optional[str], record: dict, updated_at: datetime) -> dict:
    content = {"entries": record.get("entries") or [], "context": record.get("context")}
    safe = interaction_log.bson_safe(content)
    packed = None
    if len(bson.encode(safe)) > settings.INTERACTION_INLINE_MAX_KB * 1024:
        # Complete, but compressed: some MongoDB services accept only small documents.
        packed = gzip.compress(json.dumps(content, ensure_ascii=False, default=str).encode("utf-8", "replace"))
        safe = {"entries": None, "context": None}
    doc = {
        "_id": f"{user_key}:{record['id']}", "conversation_id": record["id"], "user_key": user_key,
        **{k: v for k, v in _summary(record).items() if k not in ("id", "updated_at")},
        "active_id": record.get("active_id"), "updated_at": updated_at,
    }
    if user_id:
        doc["user_id"] = user_id.strip()
    return {**interaction_log.bson_safe(doc), **safe, "content_gzip": packed}


def _mongo_run(what: str, action):
    try:
        return mongo_store.run(what, action)
    except Exception as e:  # logged with its cause by mongo_store
        raise HistoryUnavailable(f"{what}: {type(e).__name__}") from e


def _from_document(doc: dict) -> dict:
    return {**doc, "id": doc["conversation_id"], "updated_at": doc["updated_at"].isoformat()}


def _mongo_list(user_id: str) -> list:
    wanted = {"user_key": _user_key(user_id), "deleted": {"$ne": True}}
    fields = {k: 1 for k in (*SUMMARY_FIELDS, "conversation_id")}
    docs = _mongo_run("history list", lambda c: list(
        c(mongo_store.CONVERSATIONS).find(wanted, fields).sort("updated_at", -1).limit(settings.HISTORY_MAX_CONVERSATIONS)))
    return [_summary(_from_document(d)) for d in docs]


def _mongo_get(user_id: str, conversation_id: str) -> dict:
    key = f"{_user_key(user_id)}:{_check_id(conversation_id)}"
    doc = _mongo_run("history read", lambda c: c(mongo_store.CONVERSATIONS).find_one({"_id": key, "deleted": {"$ne": True}}))
    if doc is None:
        raise HistoryError("not_found", "That conversation is no longer in your history.")
    if doc.get("content_gzip"):
        content = json.loads(gzip.decompress(doc["content_gzip"]))
    else:
        content = interaction_log.from_bson({"entries": doc.get("entries") or [], "context": doc.get("context")})
    return {**_summary(_from_document(doc)), **content, "active_id": doc.get("active_id")}


def _mongo_delete(user_id: str, conversation_id: str) -> bool:
    """Erases the content. An empty marker stays for a while, so a copy still waiting to be written cannot return."""
    user_key, cid = _user_key(user_id), _check_id(conversation_id)
    now = datetime.now(timezone.utc)
    empty = {k: None for k in ("title", "questions", "entries", "context", "content_gzip", "active_id")}

    def action(c):
        collection, key = c(mongo_store.CONVERSATIONS), f"{user_key}:{cid}"
        existed = collection.find_one({"_id": key, "deleted": {"$ne": True}}, {"_id": 1}) is not None
        collection.update_one({"_id": key}, {"$set": {
            **empty, "conversation_id": cid, "user_key": user_key, "deleted": True, "updated_at": now,
            "expires_at": now + timedelta(days=_TOMBSTONE_DAYS),
        }}, upsert=True)
        return existed

    return _mongo_run("history delete", action)


# ---------- Import of files written by earlier versions ----------

_USER_FOLDER = re.compile(r"^[0-9a-f]{32}$")


def _when(value, path: str) -> datetime:
    try:
        found = datetime.fromisoformat(str(value))
        return found if found.tzinfo else found.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.fromtimestamp(os.path.getmtime(path), timezone.utc)


def _import_file(user_key: str, path: str) -> None:
    if not path.endswith(".jsonl"):
        record = _read_json(path)
        _check_id(record.get("id"))
        mongo_store.write(mongo_store.CONVERSATIONS, {"doc": _document(user_key, None, record, _when(record.get("updated_at"), path))})
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in filter(None, map(str.strip, f)):
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("not an object")
            except ValueError:
                logger.warning("History import: skipped an unreadable line in %s", path)
                continue
            # A fixed key per line, so an interrupted import that starts again does not store it twice.
            key = hashlib.sha256(line.encode("utf-8")).hexdigest()[:32]
            doc = interaction_log.saved_document(payload, _when(payload.get("saved_at"), path), key)
            mongo_store.write(mongo_store.SAVED, {"doc": doc})


def import_files(limit: int = 200) -> int:
    """Move history files into MongoDB, some at a time. Originals are kept in "<HISTORY_DIR>-imported"."""
    root = history_dir()
    if not os.path.isdir(root):
        return 0
    done = 0
    for user_key in sorted(n for n in os.listdir(root) if _USER_FOLDER.match(n)):
        folder, target = os.path.join(root, user_key), os.path.join(f"{root.rstrip('/')}-imported", user_key)
        for name in sorted(os.listdir(folder)):
            if done >= limit:
                return done
            path = os.path.join(folder, name)
            suffix = ""
            if name.endswith((".json", ".jsonl")) and name != "index.json":
                try:
                    _import_file(user_key, path)
                except FileNotFoundError:
                    continue  # another instance was faster
                except (ValueError, TypeError, AttributeError, KeyError, mongo_store.PermanentWriteError) as e:
                    logger.error("History import: %s could not be imported and was set aside: %s", path, e)
                    suffix = ".unreadable"
                # Any other error means MongoDB is unreachable: it ends this round and the file stays for the next.
                done += 1
            os.makedirs(target, exist_ok=True)
            try:
                os.replace(path, os.path.join(target, name + suffix))
            except FileNotFoundError:
                pass
        try:
            os.rmdir(folder)
        except OSError:
            pass
    if done:
        logger.info("History import: moved %d files into MongoDB", done)
    return done


interaction_log.background_tasks.append(import_files)


def status() -> dict:
    if mongo_store.configured():
        return {"history_storage": "mongodb"}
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
    return {"history_storage": "files", "history_dir": folder, "history_writable": writable}
