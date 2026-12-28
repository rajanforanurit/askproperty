import copy
import hashlib
import json
import logging
import re
import time
from typing import Optional
import requests
from requests.adapters import HTTPAdapter
import financial_service
import interaction_log
import prompt_builder
from cache import KeyedTTLCache
from config import settings, validate_ask_ai_settings

logger = logging.getLogger(__name__)

# One pooled session: re-uses the TCP/TLS connection to the model endpoint instead of paying a fresh
# handshake (typically 100-400 ms) on every question.
_session = requests.Session()
_session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=16))
_session.mount("http://", HTTPAdapter(pool_connections=4, pool_maxsize=16))

_intent_cache = KeyedTTLCache(
    ttl_seconds=max(1, settings.INTENT_CACHE_TTL_SECONDS),
    max_entries=settings.INTENT_CACHE_MAX_ENTRIES,
    name="intent",
)


def _extra_params() -> dict:
    raw = settings.ASK_AI_EXTRA_PARAMS
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        logger.warning("ASK_AI_EXTRA_PARAMS is not valid JSON; ignoring it.")
        return {}
    return value if isinstance(value, dict) else {}

# Last outcome of a call to the model, shown on /health so a failing AI setup can be diagnosed from a browser.
_ai_state: dict = {"last_ok_at": None, "last_error": None, "last_call": None}


def _describe_failure(error: Exception) -> dict:
    """Status and provider message of a failed model call (never includes the API key)."""
    info = {"type": type(error).__name__, "status": None, "message": str(error)[:300]}
    response = getattr(error, "response", None)
    if response is not None:
        info["status"] = response.status_code
        body = ""
        try:
            data = response.json()
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, dict):
                body = str(err.get("message") or err.get("code") or "")
            elif err:
                body = str(err)
            else:
                body = json.dumps(data)[:300]
        except ValueError:
            body = (response.text or "")[:300]
        info["message"] = body[:300] or info["message"]
    key = settings.ASK_AI_API_KEY
    if key and len(key) > 6:
        info["message"] = info["message"].replace(key, "***")
    return info


def _record_failure(code: str, error: Exception) -> None:
    info = _describe_failure(error)
    info.update({"code": code, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    _ai_state["last_error"] = info
    interaction_log.note_model(error=dict(info))
    hint = {
        401: "the API key is wrong or not valid for this endpoint",
        403: "the key has no access to this model or endpoint",
        404: "the endpoint URL or model / deployment name is wrong",
        429: "rate limit or quota exceeded at the AI provider",
    }.get(info["status"] or 0, "")
    logger.error("Ask AI model call failed: %s status=%s %s | %s", info["type"], info["status"],
                 f"({hint})" if hint else "", info["message"])


def ai_status() -> dict:
    return {
        "configured": all([settings.ASK_AI_ENDPOINT, settings.ASK_AI_API_KEY, settings.ASK_AI_MODEL_NAME]),
        "model": settings.ASK_AI_MODEL_NAME or None,
        "timeout_seconds": settings.ASK_AI_TIMEOUT_SECONDS,
        "extra_params": _extra_params() or None,
        "last_ok_at": _ai_state["last_ok_at"],
        "last_call": _ai_state["last_call"],
        "last_error": _ai_state["last_error"],
    }


def check_model() -> dict:
    """One tiny live call to the model, for /admin/ai-check."""
    validate_ask_ai_settings()
    started = time.perf_counter()
    try:
        response = _session.post(
            settings.ASK_AI_ENDPOINT,
            headers={"Content-Type": "application/json", "api-key": settings.ASK_AI_API_KEY,
                     "Authorization": f"Bearer {settings.ASK_AI_API_KEY}"},
            json={"model": settings.ASK_AI_MODEL_NAME, "temperature": 0, "max_tokens": 20,
                  "messages": [{"role": "user", "content": 'Reply with exactly: {"ok": true}'}], **_extra_params()},
            timeout=settings.ASK_AI_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        reply = response.json()["choices"][0]["message"].get("content") or ""
        _ai_state["last_ok_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return {"ok": True, "ms": round((time.perf_counter() - started) * 1000), "reply": reply[:200]}
    except Exception as e:
        _record_failure("ai_check", e)
        return {"ok": False, "ms": round((time.perf_counter() - started) * 1000), **_describe_failure(e)}


class IntentServiceError(Exception):
    """The language-understanding step failed. `code` is safe to show to the user."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _build_prompt(user_query: str, catalog: str, context: str = "") -> str:
    return prompt_builder.build_dynamic_prompt(user_query, catalog, context)


_TOOL_NAME = "interpret_request"


def _output_params() -> dict:
    mode = settings.ASK_AI_OUTPUT_MODE
    if mode == "json_object":
        return {"response_format": {"type": "json_object"}}
    if mode == "tools":
        return {
            "tools": [{"type": "function", "function": {
                "name": _TOOL_NAME,
                "description": "Describe what the system should do for the user's question.",
                "parameters": prompt_builder.INTERPRETATION_SCHEMA,
            }}],
            "tool_choice": {"type": "function", "function": {"name": _TOOL_NAME}},
        }
    return {}


def _call_model(user_query: str, catalog: str = "", context: str = "", repair_of: str = "") -> str:
    validate_ask_ai_settings()

    headers = {
        "Content-Type": "application/json",
        "api-key": settings.ASK_AI_API_KEY,
        "Authorization": f"Bearer {settings.ASK_AI_API_KEY}",
    }
    messages = [
        {"role": "system", "content": _build_prompt(user_query, catalog, context)},
        {"role": "user", "content": user_query},
    ]
    if repair_of:
        messages += [
            {"role": "assistant", "content": repair_of[:1500]},
            {"role": "user", "content": "That was not a valid JSON object. Reply with the JSON object only."},
        ]
    payload = {
        "model": settings.ASK_AI_MODEL_NAME,
        "messages": messages,
        "temperature": 0,
        "max_tokens": settings.ASK_AI_MAX_TOKENS,
    }
    payload.update(_output_params())
    payload.update(_extra_params())

    started = time.perf_counter()
    response = _session.post(
        settings.ASK_AI_ENDPOINT,
        headers=headers,
        json=payload,
        timeout=(10, settings.ASK_AI_TIMEOUT_SECONDS),
    )
    response.raise_for_status()
    data = response.json()
    message = data["choices"][0]["message"]
    _ai_state["last_ok_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    _ai_state["last_call"] = {
        "ms": round((time.perf_counter() - started) * 1000),
        "model": data.get("model"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        # Time spent "thinking" before answering. Large numbers here mean a reasoning model: set
        # ASK_AI_EXTRA_PARAMS={"reasoning_effort":"low"} (or "minimal") or switch to a non-reasoning model.
        "reasoning_tokens": usage.get("reasoning_tokens", details.get("reasoning_tokens")),
    }
    logger.info("Ask AI model call: %s", _ai_state["last_call"])
    answer = message.get("content") or ""
    calls = message.get("tool_calls") or []
    if calls:
        arguments = (calls[0].get("function") or {}).get("arguments")
        if isinstance(arguments, str) and arguments.strip():
            answer = arguments
    interaction_log.note_model(raw_response=answer, call=dict(_ai_state["last_call"]))
    return answer


def _strip_reasoning(raw: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    if re.search(r"<think>", text, flags=re.IGNORECASE) and not re.search(r"</think>", text, flags=re.IGNORECASE):
        text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.replace("</think>", "")


def _extract_json(raw: str):
    text = _strip_reasoning(raw)
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except ValueError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = text.find("{", start + 1)
    return None


def _empty_result() -> dict:
    return {
        "intent": "unknown",
        "property_names": [],
        "nearby_count": None,
        "max_distance_miles": None,
        "constraints": [],
        "fields": [],
        "unsupported": [],
        "data_view": None,
        "metrics": [],
        "metric_constraints": [],
        "sort": None,
        "period": None,
        "visualization": None,
        "chart_metric": None,
        "location": None,
        "context_ref": "none",
        "new_topic": None,
        "include_nearby": False,
        "operation": None,
        "edit_names": [],
        "with_names": [],
        # Filled by followup_service: properties the question points to, and the figure it asks for.
        "target_keys": [],
        "ask": None,
        "carry_over": False,
    }


def _name_list(value) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    return [str(n).strip() for n in value if n is not None and str(n).strip()][:12]


def _positive_int(value):
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _positive_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number <= 0:
        return None
    return min(number, 500.0)


def _is_transient(error: Exception) -> bool:
    # A model that did not answer in time is not retried: a second full wait is what pushed answers past the
    # visual's 60 second limit. A failed connection (nothing was processed) is retried.
    if isinstance(error, requests.exceptions.ReadTimeout):
        return False
    if isinstance(error, (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError)):
        return True
    if isinstance(error, requests.exceptions.HTTPError) and error.response is not None:
        return error.response.status_code in (408, 409, 425, 429, 500, 502, 503, 504)
    return False


def _call_model_with_retry(user_query: str, catalog: str, context: str = "", attempts: int = 2, repair_of: str = "") -> str:
    for attempt in range(1, attempts + 1):
        try:
            return _call_model(user_query, catalog, context, repair_of)
        except Exception as e:
            if attempt >= attempts or not _is_transient(e):
                raise
            logger.warning("Ask AI model call failed (attempt %d/%d), retrying: %s", attempt, attempts, e)
            time.sleep(1.0)
    return ""


def resolve_intent(user_query: str, catalog: str = "", context: str = "") -> dict:
    """Parsed intent for a question. Identical (question, context, catalog) triples are served from memory.

    When the model cannot be reached, common comp questions ("compare X with its nearest properties",
    "properties within 3 miles of X", "properties in Texas", "compare A and B") are still understood by a small
    rule-based reader. Its results are not cached, so the model takes over again as soon as it is back.
    """
    try:
        if settings.INTENT_CACHE_TTL_SECONDS <= 0:
            return _resolve_intent_uncached(user_query, catalog, context)
        digest = hashlib.sha1((catalog or "").encode("utf-8")).hexdigest()
        key = (" ".join((user_query or "").lower().split()), (context or "").strip(), digest)
        # Callers mutate the returned dict, so every caller gets its own copy.
        return copy.deepcopy(_intent_cache.get(key, lambda: _resolve_intent_uncached(user_query, catalog, context)))
    except IntentServiceError as e:
        if e.code not in ("ai_unavailable", "ai_timeout", "ai_bad_response") or not settings.ASK_AI_FALLBACK:
            raise
        fallback = fallback_intent(user_query)
        if fallback is None:
            raise
        logger.warning("Ask AI unavailable (%s); answered with the rule-based reader: intent=%s names=%s location=%s",
                       e.code, fallback["intent"], fallback["property_names"], fallback["location"])
        return fallback


# ---------- Rule-based reader for common comp questions (used only when the model is unavailable) ----------

_NOUNS = r"(?:properties|property|comps?|comparables?|communities|community|apartments?|assets?|buildings?|sites?)"
_NEAREST = r"(?:nearest|closest|nearby|surrounding|neighbou?ring|near\s?by)"
_MILES = r"(?P<mi>\d+(?:\.\d+)?)\s*(?:mi\b|mi\.|miles?|mile)"
_LEAD = r"^\s*(?:please\s+)?(?:(?:can|could)\s+you\s+)?(?:show|find|list|get|give|pull|search(?:\s+for)?)?\s*(?:me\s+)?(?:all\s+)?(?:the\s+)?"
_END = r"\s*[.?!]*\s*$"

_RULES = [
    # compare 7575 Town Center with its nearest properties [within 3 miles]
    ("nearest", re.compile(
        rf"^\s*(?:please\s+)?(?:compare|benchmark|comp)\s+(?P<t>.+?)\s+(?:with|to|against|vs\.?|versus|and)\s+"
        rf"(?:its|the|their|his|her)?\s*(?:(?P<n>\d+)\s+)?{_NEAREST}(?:\s+{_NOUNS})?"
        rf"(?:\s+within\s+{_MILES})?{_END}", re.I)),
    # properties within 3 miles of 123 Main St
    ("nearest", re.compile(rf"{_LEAD}(?:(?P<n>\d+)\s+)?(?:{_NOUNS}\s+)?within\s+{_MILES}\s+(?:of|from|around)\s+(?P<t>.+?){_END}", re.I)),
    # 5 nearest properties to Lotus Apartments / closest comps near X
    ("nearest", re.compile(rf"{_LEAD}(?:(?P<n>\d+)\s+)?{_NEAREST}\s+(?:{_NOUNS}\s+)?(?:to|near|around|of|for|from)\s+(?P<t>.+?){_END}", re.I)),
    # properties near / around X
    ("nearest", re.compile(rf"{_LEAD}(?:(?P<n>\d+)\s+)?{_NOUNS}\s+(?:near|around|close\s+to|next\s+to)\s+(?P<t>.+?){_END}", re.I)),
    # properties in Texas / comps in the Austin market
    ("search", re.compile(rf"{_LEAD}{_NOUNS}\s+in\s+(?:the\s+)?(?P<loc>.+?){_END}", re.I)),
    # what (do) we have in Austin / what's in Dallas / what properties do we own in TX
    ("search", re.compile(
        rf"^\s*(?:what|which|show\s+me\s+what)\s*(?:'s|\s+is)?\s*(?:{_NOUNS}\s+)?(?:do\s+|does\s+)?(?:we|you|i|highmark)?\s*"
        rf"(?:have|own|got|hold|manage)?\s*(?:in|at|across)\s+(?:the\s+)?(?P<loc>.+?){_END}", re.I)),
    # list / show everything in Austin
    ("search", re.compile(rf"{_LEAD}(?:everything|anything|all)\s+in\s+(?:the\s+)?(?P<loc>.+?){_END}", re.I)),
    # compare A and B [and C]
    ("compare", re.compile(r"^\s*(?:please\s+)?compare\s+(?P<list>.+?)" + _END, re.I)),
]


def _clean_target(text: str) -> str:
    value = re.sub(r"^\s*(?:the|a)\s+", "", text.strip(), flags=re.I)
    return value.strip(" '\"`.,;:")


def _is_known_property(text: str) -> bool:
    try:
        import property_service  # imported here: property_service is heavier and not needed by the model path
        return bool(property_service.search_by_name(text, limit=1, active_only=True))
    except Exception:
        return False


def fallback_intent(user_query: str) -> Optional[dict]:
    query = " ".join((user_query or "").split())
    if not query or len(query) > 300:
        return None
    for intent, rule in _RULES:
        m = rule.match(query)
        if not m:
            continue
        groups = m.groupdict()
        result = _empty_result()
        result["fallback"] = True
        if intent == "search":
            place = _clean_target(groups["loc"])
            if not place:
                continue
            result.update({"intent": "search", "location": {"text": place[:200], "type": None}})
            return result
        if intent == "compare":
            parts = [_clean_target(p) for p in re.split(r"\s*(?:,|\bvs\.?\b|\bversus\b|\bwith\b|\bto\b|\band\b|&)\s*", groups["list"], flags=re.I)]
            names = [p for p in parts if p]
            if len(names) < 2:
                continue
            result.update({"intent": "compare", "property_names": names[:10]})
            return result
        target = _clean_target(groups.get("t") or "")
        if not target:
            continue
        result["intent"] = "nearest"
        result["nearby_count"] = _positive_int(groups.get("n"))
        result["max_distance_miles"] = _positive_float(groups.get("mi"))
        if _is_known_property(target):
            result["property_names"] = [target]
        else:
            # Not a property name: treat it as an address or place to measure from.
            result["location"] = {"text": target[:200], "type": None}
        return result
    return None


def _resolve_intent_uncached(user_query: str, catalog: str = "", context: str = "") -> dict:
    try:
        raw = _call_model_with_retry(user_query, catalog, context)
    except requests.exceptions.Timeout as e:
        _record_failure("ai_timeout", e)
        raise IntentServiceError("ai_timeout")
    except RuntimeError as e:
        logger.error("Ask AI is not configured: %s", e)
        raise IntentServiceError("service_not_configured")
    except Exception as e:
        _record_failure("ai_unavailable", e)
        raise IntentServiceError("ai_unavailable")

    parsed = _extract_json(raw)
    if parsed is None:
        # One format-repair attempt: models occasionally answer in prose or with broken JSON.
        try:
            raw = _call_model_with_retry(user_query, catalog, context, attempts=1, repair_of=raw)
            parsed = _extract_json(raw)
        except requests.exceptions.Timeout:
            raise IntentServiceError("ai_timeout")
        except Exception as e:
            logger.error("Ask AI repair call failed: %s: %s", type(e).__name__, e)
            interaction_log.note_model(error=_describe_failure(e))
    if parsed is None:
        logger.error("Ask AI returned no parseable JSON | raw=%s", raw[:500])
        raise IntentServiceError("ai_bad_response")

    intent = parsed.get("intent", "unknown")
    if intent not in ("search", "nearest", "compare", "list", "unknown"):
        intent = "unknown"

    names = parsed.get("property_names") or []
    if not isinstance(names, list):
        names = [str(names)]
    names = [str(n).strip() for n in names if str(n).strip()]

    try:
        data_view = financial_service.normalize_view(parsed.get("data_view"))
    except ValueError:
        data_view = None

    constraints = parsed.get("constraints")
    fields = parsed.get("fields")
    unsupported = parsed.get("unsupported")
    metrics = parsed.get("metrics")
    metric_constraints = parsed.get("metric_constraints")
    sort = parsed.get("sort")
    period = parsed.get("period")
    visualization = parsed.get("visualization")
    chart_metric = parsed.get("chart_metric")

    location = parsed.get("location")
    if isinstance(location, str):
        location = {"text": location, "type": None}
    if isinstance(location, dict) and str(location.get("text") or "").strip():
        loc_type = str(location.get("type") or "").strip().lower() or None
        location = {"text": str(location["text"]).strip()[:200], "type": loc_type}
    else:
        location = None
    context_ref = str(parsed.get("context_ref") or "none").strip().lower()
    if context_ref not in ("none", "results", "reference"):
        context_ref = "none"
    new_topic = parsed.get("new_topic")
    operation = str(parsed.get("operation") or "").strip().lower().replace("-", "_") or None
    if operation not in prompt_builder.OPERATIONS:
        operation = None
    edit_names = _name_list(parsed.get("edit_names"))
    with_names = _name_list(parsed.get("with_names"))
    if operation in ("remove", "add", "keep_only", "replace") and not edit_names and not with_names and names:
        # The model put the targets in property_names; for an edit operation that is what it meant.
        edit_names = list(names)
        names = []
    if operation in ("remove", "add", "keep_only", "replace"):
        names = []

    return {
        "location": location,
        "context_ref": context_ref,
        "new_topic": new_topic if isinstance(new_topic, bool) else None,
        "include_nearby": bool(parsed.get("include_nearby")),
        "operation": operation,
        "edit_names": edit_names,
        "with_names": with_names,
        "intent": intent,
        "property_names": names,
        "nearby_count": _positive_int(parsed.get("nearby_count")),
        "max_distance_miles": _positive_float(parsed.get("max_distance_miles")),
        "constraints": constraints if isinstance(constraints, list) else [],
        "fields": fields if isinstance(fields, list) else [],
        "unsupported": unsupported if isinstance(unsupported, list) else [],
        "data_view": data_view,
        "metrics": metrics if isinstance(metrics, list) else [],
        "metric_constraints": metric_constraints if isinstance(metric_constraints, list) else [],
        "sort": sort if isinstance(sort, dict) else None,
        "period": period if isinstance(period, dict) else None,
        "visualization": str(visualization).strip().lower() if isinstance(visualization, str) and visualization.strip() else None,
        "chart_metric": str(chart_metric).strip() if isinstance(chart_metric, str) and chart_metric.strip() else None,
    }
