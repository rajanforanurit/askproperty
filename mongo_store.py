"""MongoDB storage: one connection per process, acknowledged and repeat-safe writes, and a disk spool for outages.

Collections (created with their indexes on first use):
    interactions     one document per question asked, successful or failed (see interaction_log)
    saved_responses  one document per response saved with the Save button
    conversations    one document per conversation in the History tab (see history_service)

Every write is idempotent: the same record can be sent twice (a retry, a replay from the spool, two App Service
instances) and is still stored once. A record that cannot be written because MongoDB is unreachable is kept as a
file in the spool directory and written as soon as MongoDB answers again.
"""
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import bson
from bson.errors import BSONError
from pymongo import ASCENDING, DESCENDING, MongoClient, WriteConcern
from pymongo.errors import (
    AutoReconnect, CollectionInvalid, ConfigurationError, DocumentTooLarge, DuplicateKeyError, PyMongoError,
    ServerSelectionTimeoutError, WriteError,
)

from config import settings

logger = logging.getLogger(__name__)

INTERACTIONS = "interactions"
SAVED = "saved_responses"
CONVERSATIONS = "conversations"

# After a failed connection, wait this long before trying again. Records go to the spool in the meantime.
_RETRY_AFTER_SECONDS = 15.0
_SPOOL_MAX_FILES = 5000

_lock = threading.Lock()
_client: Optional[MongoClient] = None
_ready = False
_blocked_until = 0.0
_state: dict = {"last_ok_at": None, "last_error": None, "written": 0, "spooled": 0, "replayed": 0, "rejected": 0}


class NotConfigured(RuntimeError):
    pass


class PermanentWriteError(Exception):
    """The document itself is not acceptable, so sending it again cannot help."""


def configured() -> bool:
    return bool(settings.MONGODB_URI)


# ---------- Safe text ----------

_URI_LOGIN = re.compile(r"(mongodb(?:\+srv)?://)[^@/\s]+@", re.I)


def redact(value: Any) -> str:
    """Text without passwords or keys, for logs and stored error details."""
    text = _URI_LOGIN.sub(r"\1***@", str(value))
    for secret in (settings.DB_PASSWORD, settings.ASK_AI_API_KEY, settings.SECRET_KEY, settings.GEOCODE_API_KEY,
                   settings.MAIL_FLOW_URI, settings.SAVECHAT_URI):
        if secret and len(secret) >= 6:
            text = text.replace(secret, "***")
    return text


def _hint(error: Exception) -> str:
    text = str(error).lower()
    code = getattr(error, "code", None)
    if isinstance(error, NotConfigured):
        return "Set MONGODB_URI in the App Service environment variables and restart."
    if code == 18 or "authentication failed" in text or "bad auth" in text:
        return "Wrong MongoDB user or password in MONGODB_URI (special characters must be percent-encoded)."
    if code == 13 or "not authorized" in text or "not allowed" in text:
        return "The MongoDB user needs the readWrite role on this database."
    if "dns" in text or "nxdomain" in text or "resolution" in text:
        return "The host name in MONGODB_URI could not be resolved."
    if isinstance(error, (ServerSelectionTimeoutError, AutoReconnect)):
        return "MongoDB can't be reached. In Atlas, allow the App Service outbound IP addresses under Network Access."
    if isinstance(error, (ConfigurationError, ValueError)):
        return "MONGODB_URI is not a valid connection string."
    return ""


def _record_error(error: Exception, what: str) -> None:
    info = {"at": datetime.now(timezone.utc).isoformat(), "operation": what, "type": type(error).__name__,
            "message": redact(error)[:500], "hint": _hint(error)}
    _state["last_error"] = info
    logger.error("MongoDB %s failed: %s: %s%s", what, info["type"], info["message"],
                 f" | {info['hint']}" if info["hint"] else "")


# ---------- Connection ----------

def _connect() -> MongoClient:
    global _client
    if not configured():
        raise NotConfigured("MONGODB_URI is not set.")
    with _lock:
        if _client is None:
            _client = MongoClient(
                settings.MONGODB_URI,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                socketTimeoutMS=20000,
                maxPoolSize=10,
                tz_aware=True,
                appname="askhighmark",
            )
        return _client


def database_name() -> str:
    if settings.MONGODB_DB:
        return settings.MONGODB_DB
    try:
        # The database named in the connection string (mongodb+srv://host/<name>?...), when there is one.
        return _connect().get_default_database().name
    except ConfigurationError:
        return "askhighmark"


def _collection(name: str):
    # The write concern is set here so a "w=0" in the connection string can never make writes silently unconfirmed.
    return _connect()[database_name()].get_collection(name, write_concern=WriteConcern(w="majority", wtimeout=10000))


_INTERACTION_SCHEMA = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["request_id", "kind", "user_query", "status", "requested_at", "processing_ms"],
        "properties": {
            "request_id": {"bsonType": "string"},
            "kind": {"bsonType": "string"},
            "user_query": {"bsonType": ["string", "null"]},
            "status": {"enum": ["success", "failed"]},
            "requested_at": {"bsonType": "date"},
            "processing_ms": {"bsonType": ["int", "long", "double", "null"]},
            "error": {"bsonType": ["object", "null"]},
        },
    }
}


def _prepare(db) -> None:
    """Collections, validation and indexes. Only the connection itself is essential: the rest is best effort,
    because a restricted user or an Azure Cosmos DB account may not allow all of it."""
    try:
        # "warn": a document that breaks the rules is reported in the MongoDB log but never lost.
        db.create_collection(INTERACTIONS, validator=_INTERACTION_SCHEMA, validationAction="warn")
    except CollectionInvalid:
        pass  # already there
    except PyMongoError as e:
        if getattr(e, "code", None) != 48:  # 48 = NamespaceExists (another instance was first)
            logger.warning("MongoDB: collection validation not enabled: %s", redact(e)[:200])
    wanted = [
        (INTERACTIONS, [("requested_at", DESCENDING)], {}),
        (INTERACTIONS, [("status", ASCENDING), ("requested_at", DESCENDING)], {}),
        (INTERACTIONS, [("user_id", ASCENDING), ("requested_at", DESCENDING)], {}),
        (INTERACTIONS, [("session_id", ASCENDING), ("requested_at", ASCENDING)], {}),
        (INTERACTIONS, [("expires_at", ASCENDING)], {"expireAfterSeconds": 0}),
        (SAVED, [("user_id", ASCENDING), ("saved_at", DESCENDING)], {}),
        (CONVERSATIONS, [("user_key", ASCENDING), ("updated_at", DESCENDING)], {}),
        (CONVERSATIONS, [("expires_at", ASCENDING)], {"expireAfterSeconds": 0}),
    ]
    for collection, keys, options in wanted:
        try:
            db[collection].create_index(keys, **options)
        except PyMongoError as e:
            logger.warning("MongoDB: index %s on %s not created: %s", keys, collection, redact(e)[:200])


def _ensure_ready() -> None:
    global _ready, _blocked_until
    if _ready:
        return
    if time.monotonic() < _blocked_until:
        raise AutoReconnect("MongoDB was unreachable a moment ago; waiting before the next attempt.")
    try:
        client = _connect()
        client.admin.command("ping")
        _prepare(client[database_name()])
    except NotConfigured:
        raise
    except Exception as e:
        _blocked_until = time.monotonic() + _RETRY_AFTER_SECONDS
        _record_error(e, "connection")
        raise
    _ready = True
    logger.info("MongoDB connected: database=%s collections=%s, %s, %s", database_name(), INTERACTIONS, SAVED, CONVERSATIONS)


# ---------- Writes ----------

def _write_interaction(record: dict) -> None:
    """Insert or complete the document of one question.

    A question normally has one attempt. When the visual retries it, or reports a timeout the backend did not see,
    the extra attempt is added to the same document. A failure never replaces a recorded success.
    """
    doc, attempt = dict(record["doc"]), record["attempt"]
    rid = doc["request_id"]
    collection = _collection(INTERACTIONS)

    source_id = doc.get("cached_request_id")
    if source_id:
        # Answered from the visual's own cache: copy the complete response of the original request.
        original = collection.find_one({"_id": source_id}, {"response": 1, "response_gzip": 1, "result_code": 1})
        for key in ("response", "response_gzip", "result_code"):
            if original and original.get(key) is not None:
                doc[key] = original[key]

    on_insert = {"requested_at": doc.pop("requested_at")}
    new_attempt = {"_id": rid, "attempts.attempt_id": {"$ne": attempt["attempt_id"]}}
    may_replace = dict(new_attempt)
    if doc["status"] == "failed":
        may_replace["status"] = {"$ne": "success"}
    if doc.get("source") == "client":
        may_replace["source"] = {"$ne": "backend"}
    push = {"$push": {"attempts": attempt}}
    for _ in range(2):  # the second round covers another instance inserting the same id at the same moment
        try:
            collection.update_one(may_replace, {"$set": doc, "$setOnInsert": on_insert, **push}, upsert=True)
            return
        except DuplicateKeyError:
            continue
    # The document exists and must keep its result: add this attempt to it, unless it is already there.
    extra = {"$set": {"client_error": doc["client_error"]}} if doc.get("client_error") else {}
    collection.update_one(new_attempt, {**push, **extra})


def _write_saved(record: dict) -> None:
    doc = dict(record["doc"])
    key = doc.pop("_id")
    try:
        # Saving the same answer again updates it. A late replay never overwrites a newer save.
        _collection(SAVED).update_one(
            {"_id": key, "saved_at": {"$lte": doc["saved_at"]}},
            {"$set": doc, "$setOnInsert": {"created_at": doc["saved_at"]}},
            upsert=True,
        )
    except DuplicateKeyError:
        pass


def _write_conversation(record: dict) -> None:
    doc = dict(record["doc"])
    key = doc.pop("_id")
    try:
        # An older copy (a late replay or import) never replaces a newer one, nor brings back a deleted conversation.
        _collection(CONVERSATIONS).update_one(
            {"_id": key, "updated_at": {"$lte": doc["updated_at"]}},
            {"$set": {**doc, "deleted": False}, "$unset": {"expires_at": ""}, "$setOnInsert": {"created_at": doc["updated_at"]}},
            upsert=True,
        )
    except DuplicateKeyError:
        pass


_WRITERS = {INTERACTIONS: _write_interaction, SAVED: _write_saved, CONVERSATIONS: _write_conversation}


def write(target: str, record: dict) -> None:
    """Write one record and return only once MongoDB has confirmed it. Raises when it was not stored."""
    global _ready, _blocked_until
    _ensure_ready()
    try:
        _WRITERS[target](record)
    except (BSONError, DocumentTooLarge, OverflowError, WriteError) as e:
        _record_error(e, f"write to {target}")
        if getattr(e, "code", None) == 16500:  # Azure Cosmos DB "too many requests": worth sending again
            raise
        raise PermanentWriteError(f"{type(e).__name__}: {redact(e)[:500]}") from e
    except Exception as e:
        _record_error(e, f"write to {target}")
        if isinstance(e, AutoReconnect):
            _ready = False
            _blocked_until = time.monotonic() + _RETRY_AFTER_SECONDS
        raise
    _state["written"] += 1
    _state["last_ok_at"] = datetime.now(timezone.utc).isoformat()


def run(what: str, action):
    """Run action(collection getter), for reads and deletes. Raises when MongoDB cannot answer."""
    global _ready, _blocked_until
    _ensure_ready()
    try:
        return action(_collection)
    except Exception as e:
        _record_error(e, what)
        if isinstance(e, AutoReconnect):
            _ready = False
            _blocked_until = time.monotonic() + _RETRY_AFTER_SECONDS
        raise


def write_or_spool(target: str, record: dict) -> str:
    """Returns "stored", "spooled" (kept on disk, written later), "rejected" (not acceptable to MongoDB) or "lost".
    Never raises."""
    try:
        write(target, record)
        return "stored"
    except PermanentWriteError:
        _state["rejected"] += 1
        return "rejected"
    except Exception:
        return "spooled" if spool(target, record) else "lost"


# ---------- Spool ----------

def spool_dir() -> str:
    if settings.MONGO_SPOOL_DIR:
        return settings.MONGO_SPOOL_DIR
    # Azure App Service (Linux) keeps /home across restarts and shares it between instances.
    if os.path.isdir("/home/site"):
        return "/home/data/askhighmark/mongo-spool"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mongo-spool")


def _spool_files() -> list:
    try:
        return sorted(n for n in os.listdir(spool_dir()) if n.endswith(".bson"))
    except OSError:
        return []


def spool(target: str, record: dict) -> bool:
    try:
        folder = spool_dir()
        os.makedirs(folder, exist_ok=True)
        if len(_spool_files()) >= _SPOOL_MAX_FILES:
            raise OSError(f"the spool already holds {_SPOOL_MAX_FILES} records")
        path = os.path.join(folder, f"{time.time_ns()}-{uuid.uuid4().hex[:8]}.bson")
        with open(path + ".tmp", "wb") as f:
            f.write(bson.encode({"target": target, "record": record}))
        os.replace(path + ".tmp", path)
        _state["spooled"] += 1
        return True
    except Exception as e:
        logger.error("MongoDB record lost, it could not be kept on disk either: %s: %s", type(e).__name__, redact(e))
        return False


def replay_spool(limit: int = 100) -> int:
    """Write records kept on disk during an outage. Stops at the first sign that MongoDB is still down."""
    done = 0
    for name in _spool_files()[:limit]:
        path = os.path.join(spool_dir(), name)
        try:
            with open(path, "rb") as f:
                item = bson.decode(f.read(), bson.CodecOptions(tz_aware=True))
        except FileNotFoundError:
            continue  # another instance was faster
        except Exception as e:
            logger.error("MongoDB spool: unreadable file %s set aside: %s", name, e)
            _set_aside(path)
            continue
        try:
            write(item["target"], item["record"])
        except PermanentWriteError:
            _set_aside(path)
            continue
        except Exception:
            break
        try:
            os.remove(path)
        except OSError:
            pass
        done += 1
    if done:
        _state["replayed"] += done
        logger.info("MongoDB: wrote %d records kept during an outage", done)
    return done


def _set_aside(path: str) -> None:
    _state["rejected"] += 1
    try:
        os.replace(path, path + ".rejected")
    except OSError:
        pass


# ---------- Status ----------

def status() -> dict:
    """Short and without connection details: /health is public."""
    error = _state["last_error"]
    return {
        "configured": configured(),
        "connected": _ready,
        "last_ok_at": _state["last_ok_at"],
        "last_error": {"at": error["at"], "type": error["type"], "operation": error["operation"]} if error else None,
        "written": _state["written"],
        "waiting_on_disk": len(_spool_files()),
        "rejected": _state["rejected"],
    }


def check() -> dict:
    """Live test for /admin/mongo-check: connect, write a record, read it back, delete it."""
    global _ready, _blocked_until
    steps: dict = {}
    step = "connect"
    try:
        client = _connect()
        client.admin.command("ping")
        steps[step] = "ok"
        name = database_name()
        probes = _collection("connection_checks")
        key = uuid.uuid4().hex
        step = "write"
        confirmed = probes.insert_one({"_id": key, "at": datetime.now(timezone.utc)}).acknowledged
        steps[step] = "ok" if confirmed else "not confirmed by the server"
        step = "read"
        steps[step] = "ok" if probes.find_one({"_id": key}) else "the record written was not found"
        step = "delete"
        probes.delete_one({"_id": key})
        steps[step] = "ok"
        _blocked_until = 0.0
        step = "count"
        counts = {c: _collection(c).estimated_document_count() for c in (INTERACTIONS, SAVED, CONVERSATIONS)}
    except Exception as e:
        _record_error(e, f"check ({step})")
        steps[step] = "failed"
        return {"ok": False, "steps": steps, "error": _state["last_error"], "status": status()}
    return {"ok": all(v == "ok" for v in steps.values()), "steps": steps, "database": name, "documents": counts,
            "status": status(), "last_error": _state["last_error"]}


def close() -> None:
    global _client, _ready
    with _lock:
        if _client is not None:
            _client.close()
        _client, _ready = None, False
