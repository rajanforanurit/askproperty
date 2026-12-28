import logging
import re
import secrets
import time
import json
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, Optional
import numpy as np
import requests
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
import pandas as pd
from pydantic import BaseModel, Field
import property_service
import geo_service
import comparison_service
import financial_service
import query_service
import ai_service
import unit_service
import metric_service
import visualization_service
import errors
import location_service
import context_service
import layout_service
import selection_service
import followup_service
import answer_service
import history_service
import mail_service
import interaction_log
import mongo_store
import perf
from db import check_connection
from config import settings, validate_secret_key_settings, validate_savechat_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Ask Property Data Intelligence API", version="1.29.0")
interaction_log.APP_VERSION = app.version


@app.exception_handler(StarletteHTTPException)
async def _http_error(_request, exc):
    interaction_log.capture_error(exc)
    detail = errors.normalise_detail(exc.status_code, exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"detail": detail}, headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc):
    interaction_log.capture_error(exc)
    return JSONResponse(status_code=422, content={"detail": errors.normalise_detail(400, None)})


@app.exception_handler(Exception)
async def _unexpected_error(request, exc):
    rid = (request.scope.get("state") or {}).get("interaction_reference") or errors.new_request_id()
    logger.error("Unhandled error [%s]", rid, exc_info=exc)
    status, code = errors.classify_exception(exc)
    return JSONResponse(status_code=status, content={"detail": {"code": code, "message": errors.DEFAULT_MESSAGES[code], "request_id": rid}})


class CompareRequest(BaseModel):
    biz_keys: list[str]
    fields: Optional[list[str]] = None
    view: Optional[str] = None
    year_month_from: Optional[int] = None
    year_month_to: Optional[int] = None
    top_accounts: Optional[int] = None


class AskAIRequest(BaseModel):
    query: str
    view: Optional[str] = None
    context_property_key: Optional[str] = None
    year_month_from: Optional[int] = None
    year_month_to: Optional[int] = None
    top_accounts: Optional[int] = None
    chart: Optional[str] = None
    context: Optional[dict] = None
    # When true, /ask-ai answers immediately and tells the client which properties still need financials
    # (financials_pending / financial_keys / financial_view); the client then fetches them separately.
    defer_financials: bool = False
    # What the visual shows: the categories of its Filter pane, the rows in the order on screen, and the months of
    # the expense report. Without them the defaults apply, so an older visual keeps working.
    profit_centers: Optional[list[str]] = None
    asset_types: Optional[list[str]] = None
    screen_keys: Optional[list[str]] = None
    expense_from: Optional[int] = None
    expense_to: Optional[int] = None


class SelectionRequest(BaseModel):
    biz_keys: list[str]
    kind: str = "compare"
    subject_key: Optional[str] = None
    reference_keys: Optional[list[str]] = None
    origin: Optional[dict] = None
    view: Optional[str] = None
    fields: Optional[list[str]] = None
    metrics: Optional[list[str]] = None
    year_month_from: Optional[int] = None
    year_month_to: Optional[int] = None
    top_accounts: Optional[int] = None
    chart: Optional[str] = None
    chart_metric: Optional[str] = None
    # The conversation state the client holds; returned updated so manual ticks stay part of the conversation.
    context: Optional[dict] = None


class SaveChatRequest(BaseModel):
    query: str
    response: Any
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    metadata: Optional[dict] = None


class ClientInteraction(BaseModel):
    """A question answered by the visual itself, or that failed before the backend could answer it."""
    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    kind: str = Field(max_length=20)
    query: str = Field(max_length=4000)
    status: Literal["success", "failed"]
    answered_by: Optional[str] = Field(default=None, max_length=40)
    message: Optional[str] = Field(default=None, max_length=4000)
    response: Optional[dict] = None
    error: Optional[dict] = None
    processing_ms: Optional[float] = Field(default=None, ge=0, le=86_400_000)
    # How long ago the question ended, when the report had to wait for the connection to come back.
    age_ms: float = Field(default=0, ge=0, le=86_400_000)
    # The earlier request whose answer the visual showed again from its cache.
    cached_request_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class MailExportRequest(BaseModel):
    to: str
    file_name: str
    file_base64: str
    title: Optional[str] = None
    question: Optional[str] = None
    period: Optional[str] = None
    filters: Optional[list[str]] = None
    property_count: Optional[int] = None
    sheets: Optional[list[str]] = None


class HistoryRequest(BaseModel):
    user_id: str
    id: str
    title: Optional[str] = None
    question_count: int = 0
    saved_count: int = 0
    questions: Optional[list[str]] = None
    entries: list[Any] = []
    active_id: Optional[str] = None
    context: Optional[dict] = None


def verify_secret_key(x_secret_key: Optional[str] = Header(default=None)):
    try:
        validate_secret_key_settings()
    except RuntimeError as e:
        logger.error("%s", e)
        raise errors.fail(503, "service_not_configured")

    if not x_secret_key or not secrets.compare_digest(
        x_secret_key.encode("utf-8"), settings.SECRET_KEY.encode("utf-8")
    ):
        raise errors.fail(401, "auth_failed")


def _resolve_view(value: Optional[str]) -> Optional[str]:
    try:
        return financial_service.normalize_view(value)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _selection_size() -> int:
    return max(1, settings.DEFAULT_SELECTED_COUNT)


def _endpoint_selection(target: dict, pool: list, selected: list) -> dict:
    plan = {"display_metrics": [], "ym_from": None, "ym_to": None}
    full = _complete_pool(pool, anchors=[target], exclude=[str(target["PropertyBizKey"])])
    return _selection_payload(plan, full, selected, str(target["PropertyBizKey"]))


def _financial_payload(
    biz_keys: list[str],
    view: Optional[str],
    ym_from: Optional[int],
    ym_to: Optional[int],
    top_accounts: Optional[int] = None,
) -> dict:
    if not view:
        return {}
    try:
        return comparison_service.financial_payload(biz_keys, view, ym_from, ym_to, top_accounts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.on_event("startup")
def start_interaction_log():
    if mongo_store.configured():
        interaction_log.start()
    else:
        logger.error("MONGODB_URI is not set: questions are not logged, and history and saved responses are kept in files.")


@app.on_event("shutdown")
def stop_interaction_log():
    interaction_log.stop()


@app.on_event("startup")
def warm_cache():
    t0 = time.perf_counter()
    try:
        df = property_service.get_all_properties(force_refresh=True)
        logger.info("Startup cache warm: %d properties loaded.", len(df))
    except Exception as e:
        logger.error("Cache warm-up failed at startup: %s", e)
    perf.startup_ms["properties"] = round((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    try:
        financial_service.warm()
        logger.info("Startup cache warm: GL account lookup loaded.")
    except Exception as e:
        logger.error("GL account warm-up failed at startup: %s", e)
    perf.startup_ms["gl_accounts"] = round((time.perf_counter() - t0) * 1000)

    # The unit-months query is the heaviest load in the app; before this it was only loaded by whichever
    # user question (or /admin/unit-diagnostics call) arrived first.
    t0 = time.perf_counter()
    try:
        unit_service.warm()
        logger.info("Startup cache warm: unit months and product units loaded.")
    except Exception as e:
        logger.error("Unit warm-up failed at startup: %s", e)
    perf.startup_ms["unit_months"] = round((time.perf_counter() - t0) * 1000)
    logger.info("Startup warm-up times (ms): %s", perf.startup_ms)


@app.get("/health")
def health():
    db_ok = check_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "service":"Ask Property Data Intelligence API",
        "database_connected": db_ok,
        "cache_loaded": property_service._cache.is_loaded,
        "cache_age_seconds": round(property_service._cache.age_seconds, 1),
        "savechat_configured": bool(settings.SAVECHAT_URI),
        "mongodb": interaction_log.status(),
        **history_service.status(),
        "ai": ai_service.ai_status(),
        "mail_configured": mail_service.configured() and bool(settings.MAIL_ALLOWED_DOMAINS),
        "performance": perf.snapshot(),
        "residential_only": settings.RESIDENTIAL_ONLY,
        "default_financial_period_months": settings.FIN_DEFAULT_PERIOD_MONTHS,
    }


@app.post("/admin/refresh-cache", dependencies=[Depends(verify_secret_key)])
def refresh_cache():
    df = property_service.refresh_now()
    financial = financial_service.refresh_now()
    return {"refreshed": True, "row_count": len(df), "financial": financial}


@app.get("/admin/financial-diagnostics", dependencies=[Depends(verify_secret_key)])
def financial_diagnostics():
    return financial_service.diagnostics()


@app.get("/admin/unit-diagnostics", dependencies=[Depends(verify_secret_key)])
def unit_diagnostics():
    return unit_service.diagnostics()


@app.get("/admin/ai-check", dependencies=[Depends(verify_secret_key)])
def ai_check():
    """Makes one tiny call to the AI model and reports the provider's answer or error."""
    try:
        return ai_service.check_model()
    except RuntimeError as e:
        return {"ok": False, "code": "service_not_configured", "message": str(e)}


@app.get("/admin/mongo-check", dependencies=[Depends(verify_secret_key)])
def mongo_check():
    """Connects to MongoDB, writes a test record, reads it back and deletes it. Reports the step that fails and why."""
    return mongo_store.check()


@app.post("/interactions", status_code=202, dependencies=[Depends(verify_secret_key)])
def client_interaction(req: ClientInteraction, request: Request):
    """The visual reports questions this backend did not see or could not finish (see interaction_log.log_client)."""
    if len(json.dumps([req.response, req.error], default=str)) > 256 * 1024:
        raise errors.fail(413, "too_large", "The interaction is too large to log.")
    return {"accepted": interaction_log.log_client(req.model_dump(), interaction_log.identity(request.headers.raw))}


@app.get("/admin/asset-types", dependencies=[Depends(verify_secret_key)])
def asset_types():
    """Every AssetType in the property table and whether it is kept as a residential comp."""
    return property_service.asset_type_stats()


@app.get("/admin/financial-period", dependencies=[Depends(verify_secret_key)])
def financial_period():
    """The period the expense report uses when none is asked for (T12 over completed months)."""
    period = financial_service._resolve_period([], None, None, "actual")
    return {
        "default_months": settings.FIN_DEFAULT_PERIOD_MONTHS,
        "last_closed_month": financial_service.last_closed_month([], "actual"),
        "period": {"year_month_from": period[0], "year_month_to": period[1]} if period else None,
    }


def _history_fail(e: "history_service.HistoryError"):
    status = 404 if e.code == "not_found" else 413 if e.code == "too_large" else 400
    return errors.fail(status, e.code, e.message)


@app.post("/mail-export", dependencies=[Depends(verify_secret_key)])
def mail_export(req: MailExportRequest):
    """Emails the Excel file built by the visual to the signed-in user (see mail_service)."""
    details = {
        "Question": req.question,
        "Period": req.period,
        "Filters": req.filters,
        "Properties": req.property_count,
        "Sheets": req.sheets,
    }
    try:
        with perf.Track("mail-export") as track:
            track.step("send")
            return mail_service.send_export(req.to, req.file_name, req.file_base64, req.title or "Comp data", details)
    except mail_service.MailError as e:
        raise errors.fail(e.status, e.code, e.message)


@app.get("/history", dependencies=[Depends(verify_secret_key)])
def history_list(user_id: str = Query(..., min_length=1, max_length=320)):
    try:
        return {"items": history_service.list_conversations(user_id)}
    except history_service.HistoryError as e:
        raise _history_fail(e)
    except OSError:
        logger.exception("History list failed")
        raise errors.fail(503, "history_unavailable")


@app.get("/history/{conversation_id}", dependencies=[Depends(verify_secret_key)])
def history_get(conversation_id: str, user_id: str = Query(..., min_length=1, max_length=320)):
    try:
        return history_service.get_conversation(user_id, conversation_id)
    except history_service.HistoryError as e:
        raise _history_fail(e)
    except (OSError, ValueError):
        logger.exception("History read failed")
        raise errors.fail(503, "history_unavailable")


@app.post("/history", dependencies=[Depends(verify_secret_key)])
def history_put(req: HistoryRequest):
    try:
        return history_service.save_conversation(req.user_id, _scrub_nan(jsonable_encoder(req.model_dump(exclude={"user_id"}))))
    except history_service.HistoryError as e:
        raise _history_fail(e)
    except OSError:
        logger.exception("History write failed")
        raise errors.fail(503, "history_unavailable")


@app.delete("/history/{conversation_id}", dependencies=[Depends(verify_secret_key)])
def history_delete(conversation_id: str, user_id: str = Query(..., min_length=1, max_length=320)):
    try:
        return {"deleted": history_service.delete_conversation(user_id, conversation_id)}
    except history_service.HistoryError as e:
        raise _history_fail(e)
    except OSError:
        logger.exception("History delete failed")
        raise errors.fail(503, "history_unavailable")


@app.get("/properties/search", dependencies=[Depends(verify_secret_key)])
def search_properties(
    q: str = Query(..., min_length=1),
    limit: int = Query(5, ge=1, le=20),
    active_only: bool = Query(False),
):
    results = property_service.search_by_name(q, limit=limit, active_only=active_only)
    return {"query": q, "count": len(results), "results": results}


class _Query:
    def __init__(self, query: str):
        self.query = query


@app.get("/properties/in-area", dependencies=[Depends(verify_secret_key)])
def properties_in_area(
    name: str = Query(..., min_length=1, max_length=200),
    lat: float = Query(..., ge=-90, le=90),
    lng: float = Query(..., ge=-180, le=180),
    radius_miles: Optional[float] = Query(None, gt=0, le=500),
    north: Optional[float] = None,
    south: Optional[float] = None,
    east: Optional[float] = None,
    west: Optional[float] = None,
    profit_center: Optional[list[str]] = Query(None),
    asset_type: Optional[list[str]] = Query(None),
):
    """Properties inside an area the client already geocoded, with a nearby fallback."""
    property_service.set_scope(profit_center, asset_type)
    use_bounds = None not in (north, south, east, west) and south <= north and west <= east
    active = property_service.get_all_properties(active_only=True)
    everything = property_service.get_all_properties()
    info = {
        "requested": name, "normalized": name, "type": "region", "status": "exact", "message": None,
        "origin": {"lat": lat, "lng": lng, "source": "client", "label": name},
        "radius_miles": radius_miles, "scope": None, "matched_by": "bounds" if use_bounds else "radius",
        "geocoder": "ok", "unmapped_count": 0, "included_inactive": False,
    }
    warnings = []

    def inside(frame):
        valid = location_service._valid_coords(frame)
        if valid.empty:
            return valid.assign(distance_miles=pd.Series(dtype=float))
        miles = geo_service.haversine_distance_miles(lat, lng, valid["Latitude"].values, valid["Longitude"].values)
        valid = valid.copy()
        valid["distance_miles"] = np.round(miles, 2)
        if use_bounds:
            valid = valid[valid["Latitude"].between(south, north) & valid["Longitude"].between(west, east)]
        else:
            valid = valid[valid["distance_miles"] <= float(radius_miles or 3)]
        return valid.sort_values("distance_miles")

    found = inside(active)
    if found.empty:
        found = inside(everything)
        if not found.empty:
            info["included_inactive"] = True
            warnings.append({"code": "inactive_only", "message": "Only inactive or disposed properties are in this area, so they are shown."})
    unmapped = int(len(everything) - len(location_service._valid_coords(everything)))
    if unmapped:
        warnings.append({"code": "missing_coordinates",
                         "message": f"{unmapped} properties have no usable coordinates and could not be checked against this area."})

    total = len(found)
    if found.empty:
        for step in settings.LOCATION_FALLBACK_RADII_MILES:
            use_bounds_before, use_bounds = use_bounds, None
            radius_before, radius_miles = radius_miles, step
            found = inside(active)
            use_bounds, radius_miles = use_bounds_before, radius_before
            if not found.empty:
                n = len(found)
                info.update(status="nearby", radius_miles=step, matched_by="radius", message=(
                    f"There are no properties in {name}. Here {'is the one' if n == 1 else f'are the {n}'} within {step:g} miles of it."))
                break
        if found.empty:
            widest = settings.LOCATION_FALLBACK_RADII_MILES[-1] if settings.LOCATION_FALLBACK_RADII_MILES else 0
            info.update(status="empty", message=f"No properties were found in {name} or within {widest:g} miles of it.")

    plan = {
        "intent": "list", "names": [], "view": "actual", "task_id": query_service.new_task_id(), "constraints": [],
        "metric_constraints": [], "sort": None, "fields": [], "chart": None, "chart_metric": None,
        "display_metrics": [], "ym_from": None, "ym_to": None, "radius": None, "count": None,
        "ctx": None, "decision": {"use": "none", "new_topic": True, "refine": False},
        "layout": {"focus": "locate", "sections": list(layout_service.SECTIONS)}, "operation": "new",
    }
    pool = [query_service.clean_record(r) for r in found.to_dict(orient="records")]
    if not pool:
        return _empty_response(plan, _Query(f"Properties in {name}"), "no_results", info["message"], "list", info, warnings)
    selected = _initial_selection(plan, pool, False, listing=True)
    keys = [str(r["PropertyBizKey"]) for r in selected]
    message = _with_cap(info["message"] or f"Found {_properties(total)} in {name}.", len(pool), len(selected), "closest")
    task = _task(plan, "list", None, selected, "result", None, None, [], [], [])
    _prefetch_financials(keys, "actual", None)
    response = {
        "intent": "search", "message": message, "results": selected, "unresolved": [], **task, **_selection_payload(plan, _complete_pool(pool, origin=(lat, lng)), selected),
        "area": {"name": name, "lat": lat, "lng": lng, "radius_miles": radius_miles if not use_bounds else None,
                 "bounds": {"north": north, "south": south, "east": east, "west": west} if use_bounds else None,
                 "total_matches": total if info["status"] == "exact" else len(pool)},
    }
    return _finalize(response, _Query(f"Properties in {name}"), plan, [], keys, info, warnings, [str(r["PropertyBizKey"]) for r in pool])


@app.get("/properties/{biz_key}", dependencies=[Depends(verify_secret_key)])
def get_property(biz_key: str):
    record = property_service.get_by_bizkey(biz_key)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Property '{biz_key}' not found.")
    return record

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
    max_age=7200,  # the browser asks for permission once per two hours instead of before almost every question
)
# Sees the final answer of every question, including errors.
app.add_middleware(interaction_log.InteractionMiddleware)
# Outermost, so the log above keeps readable answers. An answer with the full property list shrinks about tenfold.
app.add_middleware(GZipMiddleware, minimum_size=1500, compresslevel=5)


@app.get("/properties/{biz_key}/unit-count", dependencies=[Depends(verify_secret_key)])
def property_unit_count(
    biz_key: str,
    year_month_from: Optional[int] = Query(None),
    year_month_to: Optional[int] = Query(None),
):
    record = property_service.get_by_bizkey(biz_key)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Property '{biz_key}' not found.")
    try:
        frame, meta = unit_service.get_period_metrics(year_month_from, year_month_to, keys=[biz_key])
        monthly = unit_service.get_monthly_unit_counts(biz_key, year_month_from, year_month_to)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    metrics = query_service.clean_record(frame.iloc[0].to_dict()) if not frame.empty else None
    return {
        "PropertyBizKey": str(record["PropertyBizKey"]),
        "PropertyName": record["PropertyName"],
        "period": meta,
        "metrics": metrics,
        "monthly": monthly,
    }


@app.get("/properties/{biz_key}/financials", dependencies=[Depends(verify_secret_key)])
def property_financials(
    biz_key: str,
    view: str = Query("actual"),
    year_month_from: Optional[int] = Query(None),
    year_month_to: Optional[int] = Query(None),
    top_accounts: Optional[int] = Query(None, ge=1, le=500),
):
    resolved_view = _resolve_view(view) or "actual"
    if property_service.get_by_bizkey(biz_key) is None:
        raise HTTPException(status_code=404, detail=f"Property '{biz_key}' not found.")
    try:
        return financial_service.get_property_financials(
            biz_key, resolved_view, year_month_from, year_month_to, top_accounts
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Financials lookup failed for %s: %s", biz_key, e)
        raise HTTPException(status_code=502, detail="Financial data is temporarily unavailable.")


@app.get("/properties/{biz_key}/nearest", dependencies=[Depends(verify_secret_key)])
def nearest_properties(
    biz_key: str,
    count: int = Query(None, ge=1, le=settings.MAX_NEARBY_COUNT),
    active_only: bool = Query(True),
    view: Optional[str] = Query(None),
    year_month_from: Optional[int] = Query(None),
    year_month_to: Optional[int] = Query(None),
):
    resolved_view = _resolve_view(view)
    try:
        result = geo_service.find_nearest_properties(
            target_biz_key=biz_key,
            count=count,
            active_only=active_only,
            return_all=True,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    pool = result["nearby"]
    selected = pool[:_selection_size()]
    result = {**result, "nearby": selected, **_endpoint_selection(result["target"], pool, selected)}
    if resolved_view:
        all_keys = [result["target"]["PropertyBizKey"]] + [p["PropertyBizKey"] for p in selected]
        result = {**result, **_financial_payload(all_keys, resolved_view, year_month_from, year_month_to)}
    return result


@app.post("/properties/compare", dependencies=[Depends(verify_secret_key)])
def compare_properties(req: CompareRequest):
    if len(req.biz_keys) < 2:
        raise HTTPException(status_code=400, detail="Provide at least two PropertyBizKeys to compare.")
    resolved_view = _resolve_view(req.view)
    try:
        with perf.Track("expense-figures") as track:
            track.info["properties"] = len(req.biz_keys)
            track.step("database")
            return comparison_service.build_comparison(
            req.biz_keys,
            fields=req.fields,
            view=resolved_view,
                ym_from=req.year_month_from,
                ym_to=req.year_month_to,
                top_accounts=req.top_accounts,
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/properties/{biz_key}/compare-with-nearest", dependencies=[Depends(verify_secret_key)])
def compare_with_nearest(
    biz_key: str,
    count: int = Query(None, ge=1, le=settings.MAX_NEARBY_COUNT),
    active_only: bool = Query(True),
    view: Optional[str] = Query(None),
    year_month_from: Optional[int] = Query(None),
    year_month_to: Optional[int] = Query(None),
    top_accounts: Optional[int] = Query(None, ge=1, le=500),
    profit_center: Optional[list[str]] = Query(None),
    asset_type: Optional[list[str]] = Query(None),
):
    property_service.set_scope(profit_center, asset_type)
    resolved_view = _resolve_view(view)
    try:
        nearest = geo_service.find_nearest_properties(
            target_biz_key=biz_key, count=count, active_only=active_only, return_all=True,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    pool = nearest["nearby"]
    selected = pool[:count or _selection_size()]
    all_keys = [nearest["target"]["PropertyBizKey"]] + [p["PropertyBizKey"] for p in selected]
    comparison = comparison_service.build_comparison(all_keys)

    response = {
        "target": nearest["target"],
        "nearby": selected,
        "comparison": comparison,
        **_endpoint_selection(nearest["target"], pool, selected),
    }
    response.update(_financial_payload(all_keys, resolved_view, year_month_from, year_month_to, top_accounts))
    return response


MAX_SELECTED = 50  # properties ticked at once, next to the reference property
MAX_FINANCIAL_PROPERTIES = MAX_SELECTED + 1

_prefetch_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="prefetch")


def _prefetch_financials(keys: list, view: str, period: Optional[tuple]) -> None:
    """The visual asks for these figures as soon as it has the answer. Starting now means they are ready, or at
    least on their way: both requests share one query."""
    def run():
        try:
            financial_service.compare_financials(keys, view, *(period or (None, None)))
        except Exception as e:
            logger.info("Expense figures could not be loaded ahead: %s", type(e).__name__)
    if keys:
        try:
            _prefetch_pool.submit(run)
        except RuntimeError:
            pass  # the app is stopping


def _properties(n: int) -> str:
    return f"{n} property" if n == 1 else f"{n} properties"


def _with_cap(message: str, found: int, ticked: int, which: str = "first") -> str:
    return f"{message} The {which} {ticked} are ticked; tick others to add them." if found > ticked else message


def _dedupe(items: list) -> list:
    seen = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return seen


def _nearby_error(error: Exception) -> HTTPException:
    text = str(error)
    if "coordinates" in text:
        name = text.split("'")[1] if text.startswith("Property '") and text.count("'") == 2 else re.sub(r"^Property '(.+)' \(.*$", r"\1", text)
        return errors.fail(422, "no_coordinates",
                           f"{name} has no map location in the property data, so distances from it can't be measured. "
                           "Ask for its city or market instead.")
    return errors.fail(404, "not_found", text)


def _find_nearby(target_key: str, count: Optional[int], radius: Optional[float], constraints: list, plan: dict) -> dict:
    try:
        if radius is None and not constraints and not plan["metric_constraints"] and not plan["sort"]:
            result = geo_service.find_nearest_properties(target_key, count=count, return_all=True)
            return {
                "target": query_service.clean_record(result["target"]),
                "nearby": [query_service.clean_record(r) for r in result["nearby"]],
                "applied": [],
                "metric_applied": [],
                "unsupported": [],
            }
        result = geo_service.find_relevant_properties(
            target_key,
            count=count,
            max_distance_miles=radius,
            constraints=constraints,
            metric_constraints=plan["metric_constraints"],
            sort=plan["sort"],
            display_metrics=plan["display_metrics"],
            ym_from=plan["ym_from"],
            ym_to=plan["ym_to"],
            return_all=True,
        )
    except ValueError as e:
        raise _nearby_error(e)
    return {
        "target": result["target"],
        "nearby": result["nearby"],
        "applied": result["applied_constraints"],
        "metric_applied": result["metric_constraints_applied"],
        "unsupported": result["unsupported_constraints"],
    }


def _task_notes(count: Optional[int], returned: int, radius: Optional[float], applied: list, unsupported: list) -> list:
    notes = []
    if unsupported:
        notes.append(
            "These conditions could not be applied because the property data has no matching field or value: "
            + "; ".join(unsupported) + "."
        )
    if returned == 0:
        notes.append("No properties matched the request.")
    elif count and returned < count:
        where = f" within {radius:g} miles" if radius else ""
        extra = " and your conditions" if applied else ""
        noun = "property" if returned == 1 else "properties"
        notes.append(f"Only {returned} {noun} matched{where}{extra}.")
    return notes


def _financial_bundle(keys: list, view: Optional[str], req: "AskAIRequest") -> tuple:
    if not view:
        return {}, []
    limited = keys[:MAX_FINANCIAL_PROPERTIES]
    notes = []
    if len(keys) > len(limited):
        notes.append(f"Financial figures are shown for the first {len(limited)} of {len(keys)} properties.")
    if getattr(req, "defer_financials", False):
        _prefetch_financials(limited, view, answer_service.current_period())
        return {"financials_pending": True, "financial_keys": limited, "financial_view": view}, notes
    payload = _financial_payload(limited, view, req.year_month_from, req.year_month_to, req.top_accounts)
    return payload, notes


SLIM_FIELDS = ([key for key, _label, _kind in query_service.TABLE_COLUMNS] + ["Latitude", "Longitude"]
               + query_service.HIDDEN_VALUE_FIELDS)


def _slim_record(record: dict, metric_keys: list) -> dict:
    clean = query_service.clean_record(record)
    wanted = list(SLIM_FIELDS) + metric_service.metric_columns(metric_keys)
    return {key: clean.get(key) for key in wanted if key in clean}


def _with_distances(records: list, origin: Optional[dict]) -> list:
    if not origin:
        return records
    lat, lng = origin.get("Latitude"), origin.get("Longitude")
    if lat is None or lng is None or lat != lat or lng != lng:
        return records
    out = []
    for record in records:
        item = dict(record)
        rlat, rlng = item.get("Latitude"), item.get("Longitude")
        if item.get("distance_miles") is None and rlat is not None and rlng is not None and rlat == rlat and rlng == rlng:
            miles = geo_service.haversine_distance_miles(lat, lng, np.array([rlat]), np.array([rlng]))
            item["distance_miles"] = round(float(miles[0]), 2)
        out.append(item)
    return out


def _named_pool(named: list) -> list:
    """Explicitly requested properties first, then every other property in the database."""
    seen = {str(p["PropertyBizKey"]) for p in named}
    everything = property_service.get_all_properties(scoped=False).sort_values("PropertyName").to_dict(orient="records")
    rest = [r for r in everything if str(r["PropertyBizKey"]) not in seen]
    return list(named) + rest


def _selection_payload(plan: dict, pool: list, selected: list, subject_key: Optional[str] = None,
                       pinned_keys: Optional[list] = None) -> dict:
    """Describe every available property and which ones are currently selected."""
    chosen = {str(r["PropertyBizKey"]) for r in selected}
    pinned = [str(k) for k in (pinned_keys or ([subject_key] if subject_key else []))]
    metric_keys = plan["display_metrics"]
    enriched = metric_service.attach_metrics([dict(r) for r in pool], metric_keys, plan["ym_from"], plan["ym_to"])
    properties = []
    for record in enriched:
        item = _slim_record(record, metric_keys)
        key = str(item.get("PropertyBizKey"))
        if key in pinned:
            continue
        item["PropertyBizKey"] = key
        item["selected"] = key in chosen
        properties.append(item)
    return {
        "properties": properties,
        "selection": {
            "default_count": max(1, len([r for r in selected if str(r["PropertyBizKey"]) not in pinned])),
            "selected_keys": [str(r["PropertyBizKey"]) for r in selected if str(r["PropertyBizKey"]) not in pinned],
            "subject_key": subject_key if len(pinned) <= 1 else None,
            "pinned_keys": pinned,
            "total_available": len(properties),
            # The ticked properties are exactly these: the visual shows them as sent.
            "authoritative": True,
        },
    }


def _unknown_response(task_id: str, parsed: dict, message: str, code: str = "not_understood") -> dict:
    return {
        "intent": "unknown",
        "code": code,
        "message": message,
        "raw": parsed,
        "task": {"id": task_id, "kind": "unknown", "notes": [message]},
        "markers": [],
        "table": {"columns": [], "rows": []},
    }


def _plan_period(req: "AskAIRequest", parsed: dict) -> tuple:
    if req.year_month_from is not None or req.year_month_to is not None:
        try:
            period = unit_service.normalize_period(req.year_month_from, req.year_month_to)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return period
    model_period = parsed.get("period")
    if model_period:
        try:
            period = unit_service.normalize_period(model_period.get("from"), model_period.get("to"))
        except (ValueError, AttributeError):
            period = None
        if period:
            return period
    return None, None


def _build_plan(req: "AskAIRequest") -> dict:
    button_view = _resolve_view(req.view)
    ctx = context_service.clean(req.context)
    names_by_key = property_service.name_lookup() if ctx else {}
    if ctx:
        ctx = context_service.on_screen(ctx, req.screen_keys, property_service.visible_keys())
    screen = _screen_records(ctx)
    filter_period = (req.expense_from, req.expense_to) if req.expense_from and req.expense_to else None
    answer_service.set_period(_context_period(ctx) or filter_period)

    parsed, llm_ms = None, 0
    if settings.QUICK_FOLLOW_UPS:
        parsed = (followup_service.quick_intent(req.query, ctx, screen, names_by_key) if ctx else None) or followup_service.quick_fresh(req.query)
    if parsed is None:
        hints = selection_service.mention_hints(req.query, ctx, names_by_key)
        summary = context_service.prompt_summary(ctx, lambda k: names_by_key.get(str(k)), hints)
        catalog = query_service.catalog_prompt()
        perf.step("ai_model")
        llm_started = time.perf_counter()
        parsed = ai_service.resolve_intent(req.query, catalog, summary)
        llm_ms = round((time.perf_counter() - llm_started) * 1000)
        perf.step("plan")
        parsed = followup_service.enrich(parsed, req.query, ctx, screen)
    if parsed.get("carry_over"):
        parsed = _carry_over(parsed, ctx)
    named_period = bool(parsed.get("period"))
    named_view = parsed.get("data_view")
    ask = parsed.get("ask")
    perf.note(intent=parsed.get("intent"), rule_based=bool(parsed.get("fallback")), without_model=bool(parsed.get("quick")))
    decision = context_service.decide(parsed, ctx, req.query)
    intent = parsed["intent"]
    operation = decision["operation"]
    stateful = operation in context_service.STATE_OPERATIONS
    if not stateful and ask and ask["kind"] == "extreme" and not parsed.get("sort") and intent == "list" and not parsed["property_names"]:
        # "Which property in Texas has the highest payroll?": the winner must be among the properties shown.
        parsed["sort"] = {"metric": ask["measure"], "direction": ask["direction"]}
    ctx_keys = context_service.keys_for(ctx, decision["use"])
    continuing = ctx is not None and not decision["new_topic"]

    raw_constraints = parsed.get("constraints")
    if decision["refine"] and ctx and ctx["constraints"]:
        raw_constraints = context_service.merge_constraints(ctx["constraints"], raw_constraints or [])
    raw_metric_constraints = parsed.get("metric_constraints")
    location = parsed.get("location")
    if decision["refine"] and not location and ctx and ctx["location"]:
        location = {"text": ctx["location"]["requested"], "type": ctx["location"]["type"] or None}
    if decision["use"] == "reference" and ctx:
        # Distance follow-ups ("what about 15 miles?") re-measure from the ORIGINAL reference and keep the filters.
        raw_constraints = context_service.merge_constraints(ctx["constraints"], raw_constraints or [])
        raw_metric_constraints = context_service.merge_metric_constraints(ctx["metric_constraints"], raw_metric_constraints or [])
        if not location and not ctx["reference_keys"] and ctx["location"]:
            location = {"text": ctx["location"]["requested"], "type": ctx["location"]["type"] or None}
    if continuing and not parsed.get("period") and ctx and ctx["period"]:
        parsed["period"] = ctx["period"]

    radius = parsed.get("max_distance_miles")
    wants_nearby = intent == "nearest" or parsed.get("include_nearby")
    if continuing and radius is None and wants_nearby and ctx and ctx["radius_miles"]:
        radius = ctx["radius_miles"]

    layout = layout_service.classify(
        req.query, intent, None,
        has_view=bool(button_view or parsed.get("data_view")),
        has_geography=bool(location or radius),
        single_property=len(parsed["property_names"]) == 1,
    )
    sections = list(layout["sections"])
    if stateful and not sections:
        sections = list(layout_service.SECTIONS)
    # Map, property list and expense comparison are always part of an answer; the model does not choose them.
    kept_view = ctx["view"] if ctx and stateful and operation != "reset" else None
    view = button_view or parsed.get("data_view") or kept_view or ("actual" if sections else None)
    layout = {"focus": layout["focus"], "sections": sections}

    constraints, flagged = query_service.sanitize_constraints(raw_constraints, parsed.get("unsupported"))
    fields, unsupported_fields = query_service.sanitize_fields(parsed.get("fields"))
    metric_keys, flagged_metrics = metric_service.sanitize_metrics(parsed.get("metrics"))
    metric_constraints, flagged_metric_constraints = metric_service.sanitize_metric_constraints(raw_metric_constraints)
    if stateful and ctx:
        # Follow-ups keep showing what the conversation was already showing.
        fields = fields or ctx["fields"]
        metric_keys = metric_keys or [m for m in ctx["metrics"] if metric_service.resolve_metric(m)]
    sort, flagged_sort = metric_service.sanitize_sort(parsed.get("sort"))
    flagged = _dedupe(flagged + unsupported_fields + flagged_metrics + flagged_metric_constraints + flagged_sort)

    chart = visualization_service.resolve(req.query, parsed.get("visualization"), req.chart)
    inherited_chart = None
    if not chart and stateful and ctx and ctx["chart"] and not req.chart:
        chart = inherited_chart = ctx["chart"].get("type")
    chart_metric = None
    if chart:
        chart_metric = metric_service.resolve_metric(parsed.get("chart_metric") or (ctx["chart"].get("metric") if inherited_chart else None))
        if chart_metric is None:
            if sort and sort["metric"] in metric_service.METRICS:
                chart_metric = sort["metric"]
            elif metric_keys:
                chart_metric = metric_keys[0]
            elif metric_constraints:
                chart_metric = metric_constraints[0]["metric"]
            else:
                chart_metric = "units"

    display_metrics = metric_service.display_metrics(metric_keys, metric_constraints, sort, chart_metric)
    ym_from, ym_to = _plan_period(req, parsed)
    expense_period = (ym_from, ym_to) if ym_from and ym_to else None
    answer_service.set_period(expense_period or filter_period)

    return {
        "ask": ask,
        "target_keys": parsed.get("target_keys") or [],
        # Months named in this conversation; they apply to the expense report until the Filter pane is changed.
        "expense_period": expense_period,
        "opens": "financial" if (named_period or named_view or (ask and answer_service.is_expense(ask.get("measure")))) else None,
        "llm_ms": llm_ms,
        "parsed": parsed,
        "intent": intent,
        "names": parsed["property_names"],
        "view": view,
        "task_id": query_service.new_task_id(),
        "radius": radius,
        "count": parsed.get("nearby_count"),
        "constraints": constraints,
        "metric_constraints": metric_constraints,
        "sort": sort,
        "fields": fields,
        "flagged": flagged,
        "chart": chart,
        "chart_metric": chart_metric,
        "display_metrics": display_metrics,
        "ym_from": ym_from,
        "ym_to": ym_to,
        "context_key": (req.context_property_key or "").strip(),
        "location": location,
        "proximity": bool(location) and (intent == "nearest" or bool(location_service.PROXIMITY_RE.search(req.query or ""))),
        "include_nearby": bool(parsed.get("include_nearby")),
        "ctx": ctx,
        "decision": decision,
        "ctx_keys": ctx_keys,
        "layout": layout,
        "operation": operation,
        "edit_names": parsed.get("edit_names") or [],
        "with_names": parsed.get("with_names") or [],
    }


def _context_period(ctx: Optional[dict]) -> Optional[tuple]:
    period = (ctx or {}).get("period") or {}
    try:
        return unit_service.normalize_period(period.get("from"), period.get("to")) if period.get("from") else None
    except ValueError:
        return None


def _screen_records(ctx: Optional[dict]) -> list:
    """The rows on screen, in their order, with distances from the reference."""
    if not ctx:
        return []
    origin = selection_service.origin_of(ctx)
    records = [query_service.clean_record(r) for r in property_service.get_many(ctx["result_keys"])]
    return _with_distances(records, {"Latitude": origin[0], "Longitude": origin[1]}) if origin else records


_PLACE_FIELDS = ("State", "City", "Market", "MSA")


def _carry_over(parsed: dict, ctx: dict) -> dict:
    """"Do the same for Austin": a new place or property with the filters, sorting and months of the search before."""
    mine = {c.get("field") for c in parsed.get("constraints") or [] if isinstance(c, dict)}
    parsed["constraints"] = list(parsed.get("constraints") or []) + [
        c for c in ctx["constraints"] if c.get("field") not in _PLACE_FIELDS and c.get("field") not in mine]
    parsed["metric_constraints"] = context_service.merge_metric_constraints(ctx["metric_constraints"], parsed.get("metric_constraints") or [])
    parsed["sort"] = parsed.get("sort") or ctx["sort"]
    parsed["nearby_count"] = parsed.get("nearby_count") or ctx["count"]
    parsed["data_view"] = parsed.get("data_view") or ctx["view"]
    parsed["period"] = parsed.get("period") or ctx["period"]
    parsed["operation"], parsed["context_ref"], parsed["new_topic"] = "new", "none", True
    if parsed.get("property_names") and ctx["reference_keys"]:
        parsed["intent"] = "compare" if ctx["intent"] == "compare" else "nearest"
        parsed["include_nearby"] = True
    if ctx["radius_miles"] and (parsed.get("property_names") or not ctx["reference_keys"]):
        parsed["max_distance_miles"] = parsed.get("max_distance_miles") or ctx["radius_miles"]
    return parsed


def _period_notes(plan: dict) -> tuple:
    if not plan["display_metrics"]:
        return None, []
    try:
        period = unit_service.describe_period(plan["ym_from"], plan["ym_to"])
    except ValueError:
        period = None
    if period is None:
        return None, ["Unit data is not available, so unit-based metrics could not be calculated."]
    if period["source"] == "product_table":
        return period, ["Unit counts come from the property table because monthly unit data is unavailable."]
    months = answer_service.period_text(period)
    note = f"Unit counts are {'averages for ' if period['year_month_from'] != period['year_month_to'] else 'for '}{months}."
    return period, [note]


def _task(plan: dict, kind: str, subject: Optional[dict], others: list, role: str, radius: Optional[float],
          count: Optional[int], applied: list, unsupported: list, notes: list,
          metric_applied: Optional[list] = None) -> dict:
    period, period_notes = _period_notes(plan)
    keys = plan["display_metrics"]
    subject_record = metric_service.attach_metrics([subject], keys, plan["ym_from"], plan["ym_to"])[0] if subject else None
    other_records = metric_service.attach_metrics(list(others), keys, plan["ym_from"], plan["ym_to"])
    extra = {
        "period": period,
        "metrics": keys,
        "metric_constraints_applied": metric_applied or [],
        "sort": plan["sort"],
        "fields": plan["fields"],
        "interpretation": {
            "intent": plan["intent"],
            "property_names": plan["names"],
            "constraints": plan["constraints"],
            "metric_constraints": plan["metric_constraints"],
            "sort": plan["sort"],
            "visualization": plan["chart"],
            "chart_metric": plan["chart_metric"],
        },
    }
    return query_service.build_task(
        plan["task_id"], kind, subject_record, other_records, role, plan["view"], radius, count,
        applied, unsupported, notes + period_notes, plan["fields"], keys, extra,
    )


def _present(response: dict, plan: dict) -> dict:
    response["output_format"] = "table"
    response["visualization"] = None
    chart = plan["chart"]
    if not chart:
        return response
    table = response.get("table") or {}
    if not table.get("rows"):
        return response
    column = metric_service.metric_definition(plan["chart_metric"])["column"]
    spec, note = visualization_service.build(chart, table, column)
    if spec is not None:
        response["output_format"] = chart
        response["visualization"] = spec
    elif note:
        response.setdefault("task", {}).setdefault("notes", []).append(note)
    return response


_AI_STATUS = {"ai_timeout": 504, "ai_unavailable": 503, "ai_bad_response": 502, "service_not_configured": 503}


@app.post("/ask-ai", dependencies=[Depends(verify_secret_key)])
def ask_ai(req: AskAIRequest):
    track = perf.Track("ask-ai")
    property_service.set_scope(req.profit_centers, req.asset_types)
    try:
        with track:
            try:
                return _ask_ai(req)
            except Exception as e:
                interaction_log.capture_error(e)
                interaction_log.note(failed_step=track.step_name)
                raise
            finally:
                interaction_log.note(steps_ms=track.steps)
    except HTTPException:
        raise
    except ai_service.IntentServiceError as e:
        raise errors.fail(_AI_STATUS.get(e.code, 503), e.code)
    except Exception as e:
        rid = interaction_log.reference() or errors.new_request_id()
        logger.exception("ask-ai failed [%s]", rid)
        status, code = errors.classify_exception(e)
        raise errors.fail(status, code, request_id=rid)


def _complete_pool(pool: list, anchors: Optional[list] = None, origin: Optional[tuple] = None,
                   exclude: Optional[list] = None) -> list:
    """The selection list always shows every property; a distance or filter only decides what is ticked."""
    skip = {str(r["PropertyBizKey"]) for r in pool} | {str(k) for k in (exclude or [])}
    frame = property_service.get_all_properties(active_only=True, scoped=False)
    rest = frame[~frame["PropertyBizKey"].astype(str).isin(skip)].copy()
    if rest.empty:
        return list(pool)

    points = []
    for anchor in anchors or []:
        lat, lng = anchor.get("Latitude"), anchor.get("Longitude")
        if lat is not None and lng is not None and lat == lat and lng == lng:
            points.append((float(lat), float(lng)))
    if origin:
        points.append((float(origin[0]), float(origin[1])))

    if points:
        lat = pd.to_numeric(rest["Latitude"], errors="coerce")
        lng = pd.to_numeric(rest["Longitude"], errors="coerce")
        valid = (lat.notna() & lng.notna()).values
        best = np.full(len(rest), np.nan)
        for plat, plng in points:
            d = geo_service.haversine_distance_miles(plat, plng, lat.fillna(0).values, lng.fillna(0).values)
            d = np.where(valid, d, np.nan)
            best = np.fmin(best, d)
        rest["distance_miles"] = np.round(best, 2)
        rest = rest.sort_values(["distance_miles", "PropertyName"], na_position="last")
    else:
        rest = rest.sort_values("PropertyName")
    return list(pool) + [query_service.clean_record(r) for r in rest.to_dict(orient="records")]


def _initial_selection(plan: dict, pool: list, radius_driven: bool, listing: bool = False) -> list:
    """Which properties start ticked: an explicit count, everything the radius qualifies, every match of a list or
    place search, else (nearest properties) the default few."""
    if not pool:
        return []
    count = plan.get("count")
    if count:
        size = min(int(count), len(pool))
    elif radius_driven:
        size = MAX_SELECTED
    else:
        size = settings.LIST_SELECTED_COUNT if listing else _selection_size()
    return pool[:max(1, min(size, MAX_SELECTED))]


def _mark_references(response: dict, reference_keys: list) -> dict:
    refs = {str(k) for k in reference_keys}
    for row in (response.get("table") or {}).get("rows", []):
        row["is_subject"] = row.get("key") in refs
    for marker in response.get("markers", []):
        if marker.get("key") in refs:
            marker["role"] = "subject"
    task = response.get("task")
    if isinstance(task, dict):
        task["reference_keys"] = [str(k) for k in reference_keys]
    return response


def _collect_warnings(response: dict, extra: Optional[list] = None) -> list:
    warnings = list(extra or [])
    task = response.get("task") or {}
    if task.get("unplotted"):
        warnings.append({
            "code": "missing_coordinates",
            "message": "Some properties cannot be mapped because their location coordinates are unavailable.",
        })
    if response.get("financials_error"):
        warnings.append({
            "code": "financials_unavailable",
            "message": "The property results are available, but the financial data could not be loaded.",
        })
    seen, out = set(), []
    for w in warnings:
        if w["code"] not in seen:
            seen.add(w["code"])
            out.append(w)
    return out


def _finalize(response: dict, req: "AskAIRequest", plan: dict, reference_keys: list, result_keys: list,
              location: Optional[dict] = None, warnings: Optional[list] = None,
              pool_keys: Optional[list] = None, state_patch: Optional[dict] = None) -> dict:
    response["warnings"] = _collect_warnings(response, warnings)
    if location:
        response["location"] = location
    # An unsuccessful answer (nothing found, not understood, edit refused) never touches the saved state:
    # the client keeps the last successful selection and can simply ask a corrected question.
    failed = bool(response.get("code")) or not (response.get("table") or {}).get("rows")
    if not failed:
        if plan.get("expense_period"):
            response["expense_period"] = {"year_month_from": plan["expense_period"][0], "year_month_to": plan["expense_period"][1]}
        if plan.get("opens"):
            response["opens"] = plan["opens"]
    if response.get("message") and (plan.get("ask") or plan.get("says")):
        # The words are the answer, so the visual shows the chat panel they appear in.
        response["read_message"] = True
    response["layout"] = layout_service.enforce(plan["layout"], response)
    if failed:
        response["context"] = context_service.preserved(plan["ctx"])
        response["state"] = {"committed": False}
    else:
        response["context"] = context_service.next_context(
            plan["ctx"], plan["decision"], req.query, plan, reference_keys, result_keys, location, pool_keys, state_patch,
        )
        response["context"]["last_answer"] = str(response.get("message") or "")[:300]
        response["state"] = {"committed": True, "operation": plan.get("operation") or "new"}
    return response


def _ask_ai(req: AskAIRequest):
    started = time.perf_counter()
    perf.step("context")
    plan = _build_plan(req)
    planned = time.perf_counter()
    perf.step("search")
    response = _execute(req, plan)
    executed = time.perf_counter()
    perf.step("present")
    response = _present(response, plan)
    done = time.perf_counter()
    timings = {
        "llm": plan.get("llm_ms", 0),
        "plan": round((planned - started) * 1000),
        "execute": round((executed - planned) * 1000),
        "present": round((done - executed) * 1000),
        "total": round((done - started) * 1000),
    }
    logger.info("ask-ai timings_ms=%s intent=%s", timings, plan.get("intent"))
    if isinstance(response, dict):
        response["timings_ms"] = timings
    return response


def _empty_response(plan: dict, req: "AskAIRequest", code: str, message: str, intent: str,
                    location: Optional[dict] = None, warnings: Optional[list] = None) -> dict:
    response = {
        "intent": intent if intent != "list" else "search",
        "code": code,
        "message": message,
        "unresolved": [],
        "task": {"id": plan["task_id"], "kind": intent, "notes": [message]},
        "markers": [],
        "table": {"columns": [], "rows": []},
    }
    return _finalize(response, req, plan, [], [], location, warnings)


def _fail(plan: dict, req: "AskAIRequest", code: str, message: str, unresolved: Optional[list] = None,
          suggestions: Optional[list] = None) -> dict:
    """An edit that could not be applied. The saved state is left exactly as it was."""
    response = _empty_response(plan, req, code, message, "search")
    response["unresolved"] = unresolved or []
    if suggestions:
        response["suggestions"] = suggestions
    return response


def _list_names(names: list) -> str:
    names = [f"“{n}”" for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _kind_for(plan: dict, ctx: dict) -> str:
    if plan["intent"] == "compare":
        return "compare"
    previous = ctx.get("intent") or "list"
    return previous if previous in ("nearest", "compare") else "list"


def _state_location(ctx: dict) -> Optional[dict]:
    """Location block for a follow-up so the reference point stays on the map."""
    origin = selection_service.origin_of(ctx)
    if not origin:
        return None
    refs = property_service.get_many(ctx["reference_keys"])
    point = ctx.get("reference_point") or {}
    requested = (ctx["location"] or {}).get("requested") or (refs[0]["PropertyName"] if refs else point.get("label")) or "Reference"
    return {
        "requested": str(requested), "type": (ctx["location"] or {}).get("type") or "address", "status": "exact",
        "message": None, "radius_miles": ctx["radius_miles"],
        "origin": {"lat": origin[0], "lng": origin[1], "source": "state", "label": str(requested)},
    }


def _state_response(req: "AskAIRequest", plan: dict, ctx: dict, patch: dict, selected: list, message: str,
                    applied: list, metric_applied: list, unsupported: list, notes: list, unresolved: list) -> dict:
    """One response builder for every follow-up operation: reference + selection, always with the three sections."""
    origin = selection_service.origin_of(ctx)
    ref_keys = list(ctx["reference_keys"])
    refs = selection_service.records_for(ref_keys, origin)
    keys = ref_keys + [str(r["PropertyBizKey"]) for r in selected]
    kind = _kind_for(plan, ctx)
    financials, fin_notes = _financial_bundle(keys, plan["view"], req)
    task = _task(plan, kind, None, refs + selected, "comparison" if kind == "compare" else "result",
                 ctx["radius_miles"], None, applied, unsupported, notes + fin_notes, metric_applied)
    pool = selection_service.records_for(patch["pool_keys"], origin)
    if patch.get("sort"):
        # The list on screen follows the order of this pool: the sorted properties first, then the unticked ones.
        chosen = {str(r["PropertyBizKey"]) for r in selected}
        pool = list(selected) + [r for r in pool if str(r["PropertyBizKey"]) not in chosen]
    full = _complete_pool(pool, anchors=refs, origin=origin, exclude=ref_keys)
    selection = _selection_payload(plan, full, selected, ref_keys[0] if len(ref_keys) == 1 else None, ref_keys)
    response = {
        "intent": "compare" if kind == "compare" else "search", "results": refs + selected, "references": refs,
        "unresolved": unresolved, "message": message, **task, **financials, **selection,
    }
    _mark_references(response, ref_keys)
    return _finalize(response, req, plan, ref_keys, keys, _state_location(ctx), None, patch["pool_keys"], patch)


def _execute_state_operation(req: AskAIRequest, plan: dict):
    """remove / add / replace / keep_only / refine / analyze / reset / undo on the existing selection."""
    ctx, op = plan["ctx"], plan["operation"]
    if op == "undo" and ctx:
        if not ctx["history"]:
            return _fail(plan, req, "nothing_to_undo", "There is nothing to undo: this is where the conversation started.")
        ctx = plan["ctx"] = {**ctx, **ctx["history"][-1], "history": ctx["history"][:-1]}
        plan["expense_period"] = _context_period(ctx)
        plan["ym_from"], plan["ym_to"] = plan["expense_period"] or (None, None)
        plan["view"] = ctx["view"] or "actual"
        plan["intent"] = ctx["intent"] or "list"
        plan["fields"], plan["display_metrics"] = ctx["fields"], [m for m in ctx["metrics"] if m in metric_service.METRICS]
        answer_service.set_period(plan["expense_period"] or ((req.expense_from, req.expense_to) if req.expense_from and req.expense_to else None))
    if not ctx or not context_service.has_selection(ctx):
        return _fail(plan, req, "no_context",
                     "There are no results to change yet. Start with a search, for example “Find properties in Austin, TX”.")
    universe = property_service.name_lookup()
    refs = set(ctx["reference_keys"])
    active = context_service.active_keys(ctx)
    scope = {k: universe[k] for k in active if k in universe}
    wide = {k: n for k, n in universe.items() if k not in refs}
    unresolved, notes = [], []
    constraints, metric_constraints = ctx["constraints"], ctx["metric_constraints"]
    sort, count = ctx["sort"], ctx["count"]
    applied, metric_applied, unsupported = [], [], list(plan["flagged"])
    ym_from, ym_to = plan["ym_from"], plan["ym_to"]

    remove_keys, add_keys = [], []
    if op in context_service.EDIT_OPERATIONS and op != "replace" and plan["target_keys"]:
        # The question pointed at exact properties ("the second one", "the oldest", a full name).
        targets = [k for k in plan["target_keys"] if k in universe]
        others = [k for k in targets if k not in refs]
        if op == "remove" and not others:
            name = universe.get(plan["target_keys"][0], "That property")
            return _fail(plan, req, "reference_protected",
                         f"{name} is the reference property for this search, so it stays on the map and in the comparison. "
                         "Start a new search to use a different reference.")
        if op == "remove":
            remove_keys = [k for k in others if k in active]
            notes += [f"{universe[k]} is not in the current selection." for k in others if k not in active]
        else:
            add_keys = others
        plan["edit_names"] = [universe[k] for k in targets]
    if op in context_service.EDIT_OPERATIONS:
        named = [] if remove_keys or add_keys or plan["target_keys"] else plan["edit_names"]
        removing = named if op in ("remove", "replace") else []
        adding = plan["with_names"] if op == "replace" else named if op in ("add", "keep_only") else []
        if not removing and not adding and not plan["target_keys"]:
            return _fail(plan, req, "not_understood", "I couldn't tell which properties you meant. Name the properties, for example “Remove Woodburn I”.")
        mentions = []
        if removing:
            mentions += [("remove", m) for m in selection_service.resolve_names(removing, scope, universe, refs)]
        if adding:
            # Properties already selected are preferred, then everything else.
            for text in adding:
                mentions.append(("add", selection_service.resolve_preferring(text, scope, wide)))
        for _side, m in mentions:
            if m["status"] == "ambiguous":
                options = " or ".join(f"“{c['name']}”" for c in m["candidates"][:4])
                verb = {"remove": "Remove", "add": "Add", "replace": "Replace", "keep_only": "Keep only"}[op]
                return _fail(plan, req, "ambiguous", f"“{m['text']}” could mean {options}. Which one do you mean?",
                             [m["text"]], [{"label": f"{verb} {c['name']}", "text": f"{verb} {c['name']}"} for c in m["candidates"][:4]])
            if m["status"] == "reference":
                return _fail(plan, req, "reference_protected",
                             f"{m['name']} is the reference property for this search, so it stays on the map and in the comparison. "
                             "Start a new search to use a different reference.", [m["text"]])
        for side, m in mentions:
            if m["status"] == "missing":
                key = selection_service.fuzzy_key(m["text"], scope if side == "remove" else wide)
                if key:
                    m = {**m, "status": "resolved", "key": key, "name": universe[key]}
            if m["status"] == "resolved":
                (remove_keys if side == "remove" else add_keys).append(m["key"])
            elif m["status"] == "outside":
                notes.append(f"{m['name']} is not in the current selection.")
            else:
                unresolved.append(m["text"])
        remove_keys, add_keys = list(dict.fromkeys(remove_keys)), list(dict.fromkeys(add_keys))
        needed = (op == "remove" and remove_keys) or (op == "add" and add_keys) or (op == "keep_only" and (add_keys or plan["target_keys"])) or (op == "replace" and remove_keys and add_keys)
        if not needed:
            label = _list_names(unresolved or plan["edit_names"] + plan["with_names"])
            reason = f"{label} isn’t in the current selection." if notes and not unresolved else f"I couldn’t find a property matching {label}."
            return _fail(plan, req, "no_match", reason + " Your selection is unchanged.", unresolved)
        patch = selection_service.apply_edit(ctx, op, remove_keys, add_keys)
        names_of = lambda ks: _list_names([universe[k] for k in ks if k in universe])
        message = {
            "remove": lambda: f"Removed {names_of(remove_keys)}.",
            "add": lambda: f"{names_of(add_keys)} {'is' if len(add_keys) == 1 else 'are'} already on screen."
            if all(k in active for k in add_keys) else f"Added {names_of([k for k in add_keys if k not in active])}.",
            "replace": lambda: f"Replaced {names_of(remove_keys)} with {names_of(add_keys)}.",
            "keep_only": lambda: f"Showing only {names_of([k for k in ctx['reference_keys'] if k in universe] + add_keys)}.",
        }[op]()
        hidden = [k for k in add_keys if k not in property_service.visible_keys()]
        if hidden:
            record = property_service.get_by_bizkey(hidden[0]) or {}
            category = query_service.clean_value(record.get("ProfitCenterCategoryCurrent")) or "Unspecified"
            message += f" {universe[hidden[0]]} is in the {category} category, which the Filter hides. Tick that category under Filter to see it."
        final_keys = [k for k in patch["result_keys"] if k not in refs]
    elif op == "refine":
        new_constraints, new_metric = plan["constraints"], plan["metric_constraints"]
        if not (new_constraints or new_metric or plan["sort"] or plan["count"]):
            text = "; ".join(plan["flagged"]) if plan["flagged"] else "that filter"
            return _fail(plan, req, "unsupported_filter", f"I couldn’t apply {text}. Your selection is unchanged.")
        constraints = context_service.merge_constraints(ctx["constraints"], new_constraints)
        metric_constraints = context_service.merge_metric_constraints(ctx["metric_constraints"], new_metric)
        sort, count = plan["sort"] or ctx["sort"], plan["count"] or ctx["count"]
        candidates = [k for k in ctx["pool_keys"] if k not in set(ctx["excluded_keys"]) and k not in refs]
        if not (new_constraints or new_metric or plan["count"]):
            # Only a new order: exactly the properties on screen, sorted.
            found = {"records": selection_service.records_for(active, selection_service.origin_of(ctx), sort, ym_from, ym_to),
                     "applied": [], "metric_applied": [], "unsupported": []}
        else:
            found = selection_service.evaluate(ctx, constraints, metric_constraints, sort, count, ym_from, ym_to)
        applied, metric_applied = found["applied"], found["metric_applied"]
        unsupported = _dedupe(unsupported + found["unsupported"])
        label = followup_service.spoken(constraints, metric_constraints) or "your request"
        if not found["records"]:
            return _fail(plan, req, "no_results", f"None of the {_properties(len(candidates))} in this search match: {label}. Your selection is unchanged.")
        final_keys = [str(r["PropertyBizKey"]) for r in found["records"]]
        patch = {"result_keys": ctx["reference_keys"] + final_keys}
        order = f"{metric_service.sort_label(sort)}, {'lowest' if sort['direction'] == 'asc' else 'highest'} first" if plan["sort"] else ""
        if sort and sort["metric"] == "PropertyName" and order:
            order = "name"
        if not (new_constraints or new_metric or plan["count"]):
            message = f"Sorted by {order}."
        elif new_constraints or new_metric:
            message = f"{len(final_keys)} of {_properties(len(candidates))} match: {label}." + (f" Sorted by {order}." if order else "")
        else:
            message = f"Showing {'the ' if order else ''}{_properties(len(final_keys))}" + (f" by {order}." if order else ".")
        if ctx["reference_keys"] and len(final_keys) and (new_constraints or new_metric):
            message += " The reference property always stays."
    elif op == "reset":
        constraints, metric_constraints, sort, count = [], [], None, None
        final_keys = [k for k in ctx["base_keys"] if k not in refs]
        patch = {"result_keys": ctx["reference_keys"] + final_keys, "excluded_keys": []}
        message = f"Back to the original results: {_properties(len(final_keys))}" + (" next to the reference property." if refs else ".")
    elif op == "undo":
        final_keys = active
        patch = {k: ctx[k] for k in context_service.SNAPSHOT_FIELDS if k not in ("metrics", "fields", "chart")}
        patch["history"] = ctx["history"]
        label = followup_service.spoken(constraints, metric_constraints)
        message = f"Went back one step: {_properties(len(final_keys))}" + (" next to the reference property" if refs else "") + (f" ({label})." if label else ".")
    else:  # analyze: same selection, new view of it
        final_keys = active
        patch = {"result_keys": list(ctx["result_keys"])}
        message = ""

    origin = selection_service.origin_of(ctx)
    selected = selection_service.records_for(final_keys, origin, sort, ym_from, ym_to)
    patch.update({"constraints": constraints, "metric_constraints": metric_constraints, "sort": sort, "count": count})
    patch.setdefault("pool_keys", ctx["pool_keys"])
    patch.setdefault("excluded_keys", ctx["excluded_keys"])
    if unresolved:
        notes.append(f"Couldn't match: {', '.join(unresolved)}.")
    if op == "analyze" and plan["parsed"].get("visualization") and plan["chart"] and not plan["ask"]:
        message = f"Here is {metric_service.METRICS[plan['chart_metric']]['label'].lower()} as a {plan['chart']} chart."
    message = _answer(plan, property_service.get_many(ctx["reference_keys"]) + selected, message, ctx) or (
        f"Here is the comparison for the {_properties(len(final_keys) + len(refs))} on screen.")
    return _state_response(req, plan, ctx, patch, selected, message, applied, metric_applied, unsupported, notes, unresolved)


def _answer(plan: dict, records: list, message: str = "", ctx: Optional[dict] = None) -> str:
    """The message for a question, with what was asked worked out from the figures."""
    parts = [message] if message else []
    keys = [str(r["PropertyBizKey"]) for r in records]
    ask = plan.get("ask")
    perf.step("answer")
    if ask:
        parts.append(answer_service.answer(ask, records, None, ctx) or answer_service.unavailable(ask))
    elif plan["parsed"].get("data_view") in ("both", "budget") and keys and len(keys) <= MAX_FINANCIAL_PROPERTIES:
        parts.append(answer_service.budget_summary(keys) or "")
        plan["says"] = True
    elif plan["parsed"].get("period") and plan["expense_period"] and plan["opens"]:
        a, b = plan["expense_period"]
        parts.append(f"The expense report now covers {answer_service.period_text({'year_month_from': a, 'year_month_to': b})}.")
    return " ".join(p for p in parts if p)


def _execute_location(req: AskAIRequest, plan: dict):
    intent = plan["intent"]
    wanted = plan["location"]
    applied_holder = {"applied": [], "unsupported": [], "metric_applied": []}

    def constrain(df):
        df, applied, unsupported = query_service.apply_constraints(df, plan["constraints"], None)
        df, metric_applied, metric_unsupported = metric_service.apply_metric_constraints(
            df, plan["metric_constraints"], plan["ym_from"], plan["ym_to"], None,
        )
        applied_holder.update(applied=applied, unsupported=unsupported + metric_unsupported, metric_applied=metric_applied)
        return df

    ctx = plan["ctx"]
    known = None
    if ctx and ctx["reference_point"] and ctx["location"] and ctx["location"]["requested"] == wanted["text"]:
        known = ctx["reference_point"]
    outcome = location_service.search(wanted["text"], wanted.get("type"), plan["radius"], constrain, plan["proximity"], known)
    info = outcome["location"]
    warnings = outcome["warnings"]
    records = outcome["records"]

    if info["status"] == "unresolved":
        return _empty_response(plan, req, "location_unresolved", info["message"], intent, info, warnings)
    if not records:
        code = "no_results" if info["status"] == "empty" else "location_unresolved"
        message = info["message"] or f"No properties matched {wanted['text']}."
        if plan["constraints"] or plan["metric_constraints"]:
            message += " Try expanding the location or adjusting your criteria."
        return _empty_response(plan, req, code, message, intent, info, warnings)

    if plan["sort"]:
        frame = pd.DataFrame(records)
        frame, _, _ = metric_service.ensure_metrics(frame, plan["display_metrics"], plan["ym_from"], plan["ym_to"])
        frame = metric_service.apply_sort(frame, plan["sort"], plan["ym_from"], plan["ym_to"], fallback="PropertyName")
        records = [query_service.clean_record(r) for r in frame.to_dict(orient="records")]

    radius_driven = bool(plan["radius"]) and info["status"] == "exact"
    # A property at the typed street address is the REFERENCE: pinned, never part of the removable selection.
    ref_keys = [str(k) for k in (info.get("matched_keys") or [])]
    by_key = {str(r["PropertyBizKey"]): r for r in records}
    ref_records = [by_key[k] if k in by_key else query_service.clean_record(property_service.get_by_bizkey(k))
                   for k in ref_keys if k in by_key or property_service.get_by_bizkey(k) is not None]
    ref_keys = [str(r["PropertyBizKey"]) for r in ref_records]
    pool = [r for r in records if str(r["PropertyBizKey"]) not in set(ref_keys)]
    selected = _initial_selection(plan, pool, radius_driven, listing=True)
    keys = ref_keys + [str(r["PropertyBizKey"]) for r in selected]
    financials, fin_notes = _financial_bundle(keys, plan["view"], req)
    unsupported = _dedupe(plan["flagged"] + applied_holder["unsupported"])
    applied_all = applied_holder["applied"] + applied_holder["metric_applied"]
    notes = _task_notes(plan["count"], len(pool), plan["radius"], applied_all, unsupported) + fin_notes
    filters = followup_service.spoken(applied_holder["applied"], applied_holder["metric_applied"])
    message = info["message"] or f"Found {_properties(len(pool))} in {wanted['text']}."
    if filters:
        message = f"{message.rstrip('.')} ({filters})."
    message = _with_cap(message, len(pool), len(selected), "closest" if info.get("origin") and not plan["sort"] else "first")
    if unsupported:
        message += f" Not applied: {'; '.join(unsupported[:3])}."
    if plan["ask"] and plan["ask"]["kind"] != "count" or plan["parsed"].get("data_view") in ("both", "budget"):
        message = _answer(plan, ref_records + pool, message)
    if ref_records and not pool:
        notes = [n for n in notes if not n.startswith("No properties matched")]
    task = _task(plan, "list", None, ref_records + selected, "result", plan["radius"], plan["count"],
                 applied_holder["applied"], unsupported, notes, applied_holder["metric_applied"])
    origin = info.get("origin")
    full = _complete_pool(pool, anchors=ref_records, origin=(origin["lat"], origin["lng"]) if origin else None, exclude=ref_keys)
    selection = _selection_payload(plan, full, selected, ref_keys[0] if len(ref_keys) == 1 else None, ref_keys)
    response = {"intent": "search", "message": message, "results": ref_records + selected, "unresolved": [], **task, **financials, **selection}
    if ref_records:
        response["references"] = ref_records
        _mark_references(response, ref_keys)
    return _finalize(response, req, plan, ref_keys, keys, info, warnings, [str(r["PropertyBizKey"]) for r in pool])


def _reference_response(req: AskAIRequest, plan: dict, kind: str, refs: list, pool: list, radius: float,
                        unsupported: list, applied: list, metric_applied: list, unresolved: list,
                        extra_warnings: list, extra_notes: list):
    selected = list(pool)[:MAX_SELECTED]
    ref_keys = [str(r["PropertyBizKey"]) for r in refs]
    keys = ref_keys + [str(p["PropertyBizKey"]) for p in selected]
    comparison = None
    if kind == "compare" and len(keys) >= 2:
        comparison = comparison_service.build_comparison(
            keys, fields=plan["fields"], ym_from=plan["ym_from"], ym_to=plan["ym_to"],
        )
    financials, fin_notes = _financial_bundle(keys, plan["view"], req)
    notes = _task_notes(plan["count"], len(pool), radius, applied + metric_applied, unsupported) + fin_notes + extra_notes
    role = "comparison" if kind == "compare" else "nearby"
    task = _task(plan, kind, None, [query_service.clean_record(r) for r in refs] + selected, role, radius,
                 plan["count"], applied, unsupported, notes, metric_applied)
    response = {
        "intent": kind,
        "results": [query_service.clean_record(r) for r in refs] + selected,
        "references": [query_service.clean_record(r) for r in refs],
        "unresolved": unresolved,
        **task,
        **financials,
        **_selection_payload(plan, _complete_pool(pool, anchors=refs, exclude=ref_keys), selected, None, ref_keys),
    }
    if comparison is not None:
        response["comparison"] = comparison
    _mark_references(response, ref_keys)
    warnings = list(extra_warnings)
    if not pool:
        warnings.append({
            "code": "no_nearby",
            "message": f"No eligible properties were found within {radius:g} miles of the selected properties.",
        })
    return _finalize(response, req, plan, ref_keys, keys, None, warnings, [str(p["PropertyBizKey"]) for p in pool])


def _execute(req: AskAIRequest, plan: dict):
    parsed = plan["parsed"]
    intent = plan["intent"]
    names = plan["names"]
    view = plan["view"]
    task_id = plan["task_id"]
    radius = plan["radius"]
    count = plan["count"]
    constraints = plan["constraints"]
    metric_constraints = plan["metric_constraints"]
    flagged = plan["flagged"]
    fields = plan["fields"]
    context_key = plan["context_key"]
    ctx_keys = plan["ctx_keys"]

    generic_message = "I couldn't tell what you want to find. Try naming a property, a place (city, state, ZIP) or the conditions you care about."

    if plan["operation"] in context_service.STATE_OPERATIONS:
        return _execute_state_operation(req, plan)

    if plan["ask"] and plan["ask"]["kind"] == "groups":
        text = answer_service.answer(plan["ask"], [])
        if text and plan["ctx"] and context_service.has_selection(plan["ctx"]):
            plan["operation"] = "analyze"
            plan["decision"] = {"use": "state", "new_topic": False, "refine": False, "operation": "analyze"}
            return _execute_state_operation(req, plan)
        if text:
            return _finalize({"intent": "search", "message": text, "markers": [], "table": {"columns": [], "rows": []},
                              "task": {"id": task_id, "kind": "list", "notes": []}}, req, plan, [], [])

    if intent == "unknown":
        return _finalize(_unknown_response(task_id, parsed, generic_message), req, plan, [], [])

    if plan["location"] and not names and not ctx_keys:
        return _execute_location(req, plan)

    if intent == "list" and not names:
        refine_only = bool(ctx_keys) and not constraints and not metric_constraints and not plan["sort"]
        if not refine_only:
            if not constraints and not metric_constraints and not plan["sort"]:
                return _finalize(_unknown_response(task_id, parsed, generic_message), req, plan, [], [])
            listing = query_service.filter_properties(
                constraints,
                limit=count,
                metric_constraints=metric_constraints,
                sort=plan["sort"],
                display_metrics=plan["display_metrics"],
                ym_from=plan["ym_from"],
                ym_to=plan["ym_to"],
                return_all=True,
                restrict_keys=ctx_keys or None,
            )
            pool = listing["results"]
            unsupported = _dedupe(flagged + listing["unsupported_constraints"])
            if not pool:
                message = "No properties matched your current filters. Try expanding the location or adjusting your criteria."
                return _empty_response(plan, req, "no_results", message, intent)
            rows = _initial_selection(plan, pool, False, listing=True)
            keys = [str(r["PropertyBizKey"]) for r in rows]
            financials, fin_notes = _financial_bundle(keys, view, req)
            applied_all = listing["applied_constraints"] + listing["metric_constraints_applied"]
            notes = _task_notes(count, len(pool), None, applied_all, unsupported) + fin_notes
            filters = followup_service.spoken(listing["applied_constraints"], listing["metric_constraints_applied"])
            message = f"Found {_properties(len(pool))}{f' ({filters})' if filters else ''}."
            if count and len(pool) > len(rows):
                message = f"Showing {len(rows)} of {_properties(len(pool))}{f' ({filters})' if filters else ''}."
            else:
                message = _with_cap(message, len(pool), len(rows))
            if plan["sort"]:
                message += f" Sorted by {metric_service.sort_label(plan['sort'])}, {'lowest' if plan['sort']['direction'] == 'asc' else 'highest'} first."
            if unsupported:
                message += f" Not applied: {'; '.join(unsupported[:3])}."
            if plan["ask"] and plan["ask"]["kind"] != "count" or parsed.get("data_view") in ("both", "budget"):
                message = _answer(plan, pool, message)
            task = _task(
                plan, "list", None, rows, "result", None, count,
                listing["applied_constraints"], unsupported, notes, listing["metric_constraints_applied"],
            )
            selection = _selection_payload(plan, _complete_pool(pool), rows)
            response = {"intent": "search", "message": message, "results": rows, "unresolved": [], **task, **financials, **selection}
            return _finalize(response, req, plan, [], keys, pool_keys=[str(r["PropertyBizKey"]) for r in pool])

    if intent != "list" and not names and not ctx_keys and not context_key:
        return _finalize(_unknown_response(task_id, parsed, generic_message), req, plan, [], [])

    resolved = []
    unresolved = []
    name_notes = []
    seen = set()
    for record in property_service.get_many(ctx_keys):
        resolved.append(record)
        seen.add(str(record["PropertyBizKey"]))
    for name in names:
        matches = property_service.search_by_name(name, limit=1)
        if matches:
            name_notes += _name_notes(name, matches[0])
            plan["says"] = bool(name_notes)
        if matches and str(matches[0]["PropertyBizKey"]) not in seen:
            resolved.append(matches[0])
            seen.add(str(matches[0]["PropertyBizKey"]))
        elif not matches:
            unresolved.append(name)

    if not names and not ctx_keys and context_key:
        context = property_service.get_by_bizkey(context_key)
        if context is not None:
            resolved = [context]

    if not resolved:
        if names:
            label = ", ".join(names)
            message = f"No property matching \"{label}\" was found. Check the spelling, or search by city, state or ZIP code."
        else:
            message = "The properties from earlier in this conversation are no longer available. Ask your question again."
        response = _empty_response(plan, req, "no_match", message, intent)
        response["unresolved"] = unresolved
        return response

    effective = "nearest" if intent == "list" else intent
    wants_nearby = effective == "nearest" or radius is not None or plan["include_nearby"]
    driven = radius is not None

    ask = plan["ask"]
    if ask and names and len(resolved) == 1 and "property_key" not in ask:
        ask["property_key"] = str(resolved[0]["PropertyBizKey"])

    if effective == "search" or (effective == "compare" and len(resolved) >= 2 and not wants_nearby):
        chosen = resolved[:MAX_SELECTED]
        subject = chosen[0] if len(chosen) == 1 else None
        biz_keys = [str(p["PropertyBizKey"]) for p in chosen]
        financials, fin_notes = _financial_bundle(biz_keys, view, req)
        message = f"Comparing {_properties(len(chosen))}." if len(chosen) > 1 else f"Here is {chosen[0]['PropertyName']}."
        if unresolved:
            message += f" I couldn't find {_list_names(unresolved)}."
        message = _answer(plan, chosen, " ".join([message] + name_notes))
        if effective == "compare":
            comparison = comparison_service.build_comparison(
                biz_keys, fields=fields, ym_from=plan["ym_from"], ym_to=plan["ym_to"],
            )
            task = _task(
                plan, "compare", query_service.clean_record(chosen[0]),
                [query_service.clean_record(p) for p in chosen[1:]], "comparison",
                None, None, [], flagged, fin_notes,
            )
            selection = _selection_payload(plan, _named_pool(resolved), chosen)
            response = {"intent": "compare", "message": message, "comparison": comparison, "unresolved": unresolved, **task, **financials, **selection}
        else:
            others = [] if subject else chosen
            task = _task(plan, "search", subject, others, "result", None, None, [], flagged, fin_notes)
            selection = _selection_payload(plan, _named_pool(resolved), chosen)
            response = {"intent": "search", "message": message, "results": chosen, "unresolved": unresolved, **task, **financials, **selection}
        return _finalize(response, req, plan, [], biz_keys)

    kind = "compare" if effective == "compare" else "nearest"

    if len(resolved) >= 2:
        used_radius = radius if radius is not None else settings.DEFAULT_REFERENCE_RADIUS_MILES
        extra_notes = []
        if radius is None:
            extra_notes.append(f"No distance was given, so properties within {used_radius:g} miles were included.")
        try:
            found = geo_service.find_near_references(
                [str(p["PropertyBizKey"]) for p in resolved], used_radius, constraints,
                plan["metric_constraints"], plan["sort"], plan["display_metrics"], plan["ym_from"], plan["ym_to"],
            )
        except ValueError as e:
            raise _nearby_error(e)
        warnings = []
        if found["skipped_references"]:
            warnings.append({
                "code": "missing_coordinates",
                "message": "Some reference properties have no coordinates and were not used as search centres: "
                           + ", ".join(found["skipped_references"]) + ".",
            })
        if found["skipped_candidates"]:
            warnings.append({
                "code": "missing_coordinates",
                "message": f"{found['skipped_candidates']} other properties have no usable coordinates and could not be checked for distance.",
            })
        unsupported = _dedupe(flagged + found["unsupported_constraints"])
        return _reference_response(
            req, plan, kind, found["references"], found["nearby"], used_radius, unsupported,
            found["applied_constraints"], found["metric_constraints_applied"], unresolved, warnings, extra_notes,
        )

    found = _find_nearby(resolved[0]["PropertyBizKey"], count, radius, constraints, plan)
    unsupported = _dedupe(flagged + found["unsupported"])
    pool = found["nearby"]
    selected = _initial_selection(plan, pool, driven)
    target_key = str(found["target"]["PropertyBizKey"])
    all_keys = [target_key] + [str(p["PropertyBizKey"]) for p in selected]
    notes = _task_notes(count, len(pool), radius, found["applied"] + found["metric_applied"], unsupported) + name_notes
    comparison = None
    if kind == "compare":
        comparison = comparison_service.build_comparison(
            all_keys, fields=fields, ym_from=plan["ym_from"], ym_to=plan["ym_to"],
        )
    financials, fin_notes = _financial_bundle(all_keys, view, req)
    task = _task(
        plan, kind, found["target"], selected, "comparison" if kind == "compare" else "nearby", radius, count,
        found["applied"], unsupported, notes + fin_notes, found["metric_applied"],
    )
    selection = _selection_payload(
        plan, _complete_pool(pool, anchors=[found["target"]], exclude=[target_key]), selected, target_key,
    )
    response = {
        "intent": kind,
        "target": found["target"],
        "nearby": selected,
        "unresolved": unresolved,
        **task,
        **financials,
        **selection,
    }
    if comparison is not None:
        response["comparison"] = comparison
    if selected:
        filters = followup_service.spoken(found["applied"], found["metric_applied"])
        where = f" within {radius:g} miles" if radius else ""
        lead = f"Comparing {found['target']['PropertyName']} with" if kind == "compare" else f"Here is {found['target']['PropertyName']} and"
        what = f"{'its ' if not radius and not filters else ''}{len(selected)} {'nearest ' if not radius else ''}{'property' if len(selected) == 1 else 'properties'}"
        message = f"{lead} {what}{where}{f' ({filters})' if filters else ''}."
        if radius:
            message = _with_cap(message.replace(what, f"{len(pool)} {'property' if len(pool) == 1 else 'properties'}"), len(pool), len(selected), "closest")
        if unsupported:
            message += f" Not applied: {'; '.join(unsupported[:3])}."
        response["message"] = _answer(plan, [found["target"]] + selected, " ".join([message] + name_notes))
    warnings = []
    if not pool:
        where = f" within {radius:g} miles" if radius else ""
        warnings.append({
            "code": "no_nearby",
            "message": f"No eligible properties were found{where} of the selected property.",
        })
    # A follow-up filter narrows what this search found. Without a distance that is the few nearest properties, not
    # the hundreds of others that were only ranked to find them.
    scope = pool if driven else selected
    return _finalize(response, req, plan, [target_key], all_keys, None, warnings, [str(p["PropertyBizKey"]) for p in scope])


def _name_notes(typed: str, record: dict) -> list:
    """Say so when a name was read differently from how it was typed, or when it fits more than one record."""
    name = str(record["PropertyName"])
    notes = []
    if not selection_service._contiguous(selection_service.tokens(typed), selection_service.tokens(name)):
        notes.append(f"I read “{typed}” as “{name}”.")
    twins = property_service.same_name(record)
    if twins:
        notes.append(f"{len(twins) + 1} records are named “{name}”; this is one of them. The other{'s are' if len(twins) > 1 else ' is'} in the list below, unticked.")
    return notes


_SELECTION_ROLES = {"nearest": "nearby", "compare": "comparison", "list": "result", "search": "result"}


@app.post("/properties/selection", dependencies=[Depends(verify_secret_key)])
def update_selection(req: SelectionRequest):
    """Rebuild map markers, table, comparison and financials for the current checkbox selection."""
    with perf.Track("selection") as track:
        track.step("search")
        response = _update_selection(req)
    ctx = context_service.clean(req.context)
    if ctx and isinstance(response, dict):
        chosen = (response.get("selection") or {}).get("selected_keys")
        response["context"] = context_service.after_manual_selection(ctx, chosen if chosen is not None else req.biz_keys)
    return response


def _update_selection(req: SelectionRequest):
    kind = (req.kind or "compare").strip().lower()
    if kind not in _SELECTION_ROLES:
        raise HTTPException(status_code=400, detail=f"Unsupported kind '{req.kind}'.")
    view = _resolve_view(req.view)
    try:
        period = unit_service.normalize_period(req.year_month_from, req.year_month_to)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    ym_from, ym_to = period if period else (None, None)

    metric_keys, _ = metric_service.sanitize_metrics(req.metrics)
    fields, _ = query_service.sanitize_fields(req.fields)
    chart = visualization_service.resolve("", None, req.chart)
    chart_metric = None
    if chart:
        chart_metric = metric_service.resolve_metric(req.chart_metric) or (metric_keys[0] if metric_keys else "units")
    display_metrics = metric_service.display_metrics(metric_keys, [], None, chart_metric)

    subject_key = (req.subject_key or "").strip()
    pinned_keys = _dedupe([str(k).strip() for k in (req.reference_keys or []) if str(k).strip()])
    if len(pinned_keys) >= 2:
        return _selection_with_references(
            req, kind, view, ym_from, ym_to, fields, chart, chart_metric, display_metrics, pinned_keys,
        )
    if len(pinned_keys) == 1 and not subject_key:
        subject_key = pinned_keys[0]
    subject = None
    if subject_key:
        subject = property_service.get_by_bizkey(subject_key)
        if subject is None:
            raise errors.fail(404, "not_found", f"Property '{subject_key}' not found.")

    records, not_found = [], []
    for key in _dedupe([str(k).strip() for k in req.biz_keys]):
        if subject is not None and key == str(subject["PropertyBizKey"]):
            continue
        record = property_service.get_by_bizkey(key)
        if record is None:
            not_found.append(key)
        else:
            records.append(record)

    origin_point = None
    if subject is None and isinstance(req.origin, dict):
        try:
            origin_point = {"Latitude": float(req.origin["lat"]), "Longitude": float(req.origin["lng"])}
        except (KeyError, TypeError, ValueError):
            origin_point = None

    if subject is not None:
        records = _with_distances(records, subject)
        records.sort(key=lambda r: (r.get("distance_miles") is None, r.get("distance_miles") or 0))
    elif origin_point is not None:
        records = _with_distances(records, origin_point)
        records.sort(key=lambda r: (r.get("distance_miles") is None, r.get("distance_miles") or 0))
    elif kind == "compare" and records:
        subject = records.pop(0)
    elif kind == "search" and len(records) == 1:
        subject = records.pop(0)

    plan = {
        "intent": kind, "names": [], "view": view, "task_id": query_service.new_task_id(),
        "constraints": [], "metric_constraints": [], "sort": None, "fields": fields,
        "chart": chart, "chart_metric": chart_metric, "display_metrics": display_metrics,
        "ym_from": ym_from, "ym_to": ym_to,
    }
    role = _SELECTION_ROLES[kind]
    notes = [f"Properties not found: {', '.join(not_found)}."] if not_found else []
    task = _task(plan, kind, subject, records, role, None, None, [], [], notes)

    everyone = ([subject] if subject is not None else []) + records
    keys = [str(p["PropertyBizKey"]) for p in everyone]
    shape = {}
    if subject_key and subject is not None:
        shape = {
            "target": query_service.clean_record(subject),
            "nearby": [query_service.clean_record(r) for r in records],
        }
    else:
        shape = {"results": [query_service.clean_record(r) for r in everyone]}
    response = {
        "intent": "search" if kind == "list" else kind,
        "unresolved": not_found,
        **shape,
        **task,
        "selection": {
            "selected_keys": [k for k in keys if k != (subject_key or None)],
            "subject_key": subject_key or None,
            "pinned_keys": [subject_key] if subject_key else [],
            "total_selected": len(everyone),
        },
    }
    if not keys:
        response["task"]["notes"].append("No properties are selected.")
        return _present(response, plan)

    if len(keys) >= 2:
        try:
            response["comparison"] = comparison_service.build_comparison(
                keys, fields=fields, ym_from=ym_from, ym_to=ym_to,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    else:
        response["comparison"] = None

    financials, fin_notes = _financial_bundle(keys, view, req)
    response.update(financials)
    response["task"]["notes"].extend(fin_notes)
    response["warnings"] = _collect_warnings(response)
    return _present(response, plan)


def _selection_with_references(req, kind, view, ym_from, ym_to, fields, chart, chart_metric,
                               display_metrics, pinned_keys):
    """Selection update when several reference properties are pinned (portfolio vs. nearby)."""
    refs = property_service.get_many(pinned_keys)
    if not refs:
        raise errors.fail(404, "not_found", "The reference properties could not be found.")
    ref_set = {str(r["PropertyBizKey"]) for r in refs}
    others, not_found = [], []
    for key in _dedupe([str(k).strip() for k in req.biz_keys]):
        if key in ref_set:
            continue
        record = property_service.get_by_bizkey(key)
        (others if record is not None else not_found).append(record if record is not None else key)

    origins = [r for r in refs if r.get("Latitude") == r.get("Latitude") and r.get("Longitude") == r.get("Longitude")
               and r.get("Latitude") is not None]
    enriched = []
    for record in others:
        item = dict(record)
        best = None
        for origin in origins:
            near = _with_distances([record], origin)[0].get("distance_miles")
            if near is not None and (best is None or near < best[0]):
                best = (near, str(origin["PropertyName"]))
        if best:
            item["distance_miles"], item["nearest_reference"] = best
        enriched.append(item)
    enriched.sort(key=lambda r: (r.get("distance_miles") is None, r.get("distance_miles") or 0))

    plan = {
        "intent": kind, "names": [], "view": view, "task_id": query_service.new_task_id(),
        "constraints": [], "metric_constraints": [], "sort": None, "fields": fields,
        "chart": chart, "chart_metric": chart_metric, "display_metrics": display_metrics,
        "ym_from": ym_from, "ym_to": ym_to,
    }
    role = _SELECTION_ROLES[kind]
    notes = [f"Properties not found: {', '.join(not_found)}."] if not_found else []
    everyone = list(refs) + enriched
    task = _task(plan, kind, None, everyone, role, None, None, [], [], notes)
    keys = [str(p["PropertyBizKey"]) for p in everyone]
    response = {
        "intent": "search" if kind == "list" else kind,
        "results": [query_service.clean_record(r) for r in everyone],
        "references": [query_service.clean_record(r) for r in refs],
        "unresolved": not_found,
        **task,
        "selection": {
            "selected_keys": [k for k in keys if k not in ref_set],
            "subject_key": None,
            "pinned_keys": [str(r["PropertyBizKey"]) for r in refs],
            "total_selected": len(keys),
        },
    }
    _mark_references(response, [str(r["PropertyBizKey"]) for r in refs])
    if len(keys) >= 2:
        response["comparison"] = comparison_service.build_comparison(keys, fields=fields, ym_from=ym_from, ym_to=ym_to)
    financials, fin_notes = _financial_bundle(keys, view, req)
    response.update(financials)
    response["task"]["notes"].extend(fin_notes)
    response["warnings"] = _collect_warnings(response)
    return _present(response, plan)


def _scrub_nan(value):
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, dict):
        return {k: _scrub_nan(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_nan(v) for v in value]
    return value


@app.post("/save-chat", dependencies=[Depends(verify_secret_key)])
def save_chat(req: SaveChatRequest):
    """Save a response in MongoDB, and send a copy to SAVECHAT_URI when one is configured.

    With MongoDB configured, only a record that is in MongoDB (or safely waiting for it) counts as saved. "database" is "stored" once MongoDB has confirmed the write,
    "spooled" when MongoDB is down and the record waits on disk, "rejected" or "lost" when it failed, and null
    when MongoDB is not configured; only then is the response kept in a file ("stored").
    """
    saved_at = datetime.now(timezone.utc).isoformat()
    try:
        payload = jsonable_encoder({
            "query": req.query,
            "response": req.response,
            "user_id": req.user_id,
            "session_id": req.session_id,
            "metadata": req.metadata,
            "saved_at": saved_at,
        })
        clean = _scrub_nan(payload)
        body = json.dumps(clean, default=str, allow_nan=False)
    except Exception:
        logger.exception("Saving chat failed: payload is not serialisable")
        raise errors.fail(400, "invalid_request", "The response could not be prepared for saving.")

    stored = False if mongo_store.configured() else history_service.store_saved_response(req.user_id, clean)
    try:
        database = interaction_log.save_response(clean)
    except Exception:
        logger.exception("Saving to MongoDB failed")
        database = "lost"

    forwarded = None
    if settings.SAVECHAT_URI:
        forwarded = False
        last_error = None
        for attempt in range(2):
            try:
                resp = requests.post(
                    settings.SAVECHAT_URI,
                    data=body.encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    timeout=settings.SAVECHAT_TIMEOUT_SECONDS,
                )
            except requests.Timeout as e:
                last_error = f"Timeout: {e}"
                break
            except requests.RequestException as e:
                last_error = f"{type(e).__name__}: {e}"
                continue
            if 200 <= resp.status_code < 300:
                forwarded = True
                break
            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code < 500:
                break
        if not forwarded:
            logger.error("Forwarding saved chat to SAVECHAT_URI failed: %s", mongo_store.redact(last_error))

    if mongo_store.configured():
        saved = database in ("stored", "spooled")
    else:
        saved = stored or forwarded
    if not saved:
        raise errors.fail(502, "save_failed")
    return {"saved": True, "saved_at": saved_at, "stored": stored, "forwarded": forwarded, "database": database}
