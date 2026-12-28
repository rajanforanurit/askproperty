import contextvars
import logging
import difflib
import re
from typing import Optional

import pandas as pd
from sqlalchemy import text

from db import get_engine
from cache import TTLCache
from config import settings
import unit_service

logger = logging.getLogger(__name__)

PRODUCT_COLUMNS = [
    "PropertyBizKey", "PropertyName", "AccountingManager", "AccountsPayableAssociate",
    "AccountsPayableManager", "AcquisitionDate", "AssetManager", "AssetType", "City",
    "Controller", "DispositionDate", "FundCurrent", "Latitude", "Longitude",
    "MaintenanceDirector", "MaintenanceManager", "ManagementCompany", "Market",
    "MarketingManager", "MSA", "ProfitCenterCategoryCurrent", "ProfitCenterCodeCurrent",
    "ProfitCenterNameCurrent", "PropertyAddress", "PropertyAgeBucket", "PropertyCampus",
    "PropertyManagementSystemID", "PropertyManagerCurrent", "PropertySizeCategory",
    "PropertyStatus", "StabilizationDate", "State", "VicePresidentOperations",
    "YearBuilt", "Zipcode",
]


def _load_properties_from_db() -> pd.DataFrame:
    cols = ", ".join(f"[{c}]" for c in PRODUCT_COLUMNS)
    if settings.AVG_PER_UNIT_COLUMN:
        cols += f", [{settings.AVG_PER_UNIT_COLUMN.replace(']', ']]')}] AS AverageDollarPerUnit"
    query = f"SELECT {cols} FROM [{settings.PRODUCT_TABLE}]"
    logger.info("Loading properties from %s", settings.PRODUCT_TABLE)

    df = pd.read_sql(text(query), get_engine())

    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df["PropertyBizKey"] = df["PropertyBizKey"].astype(str).str.strip()
    df["PropertyName"] = df["PropertyName"].astype(str).str.strip()

    df = _residential_only(df)
    logger.info("Loaded %d properties (%d with valid coordinates)",
                len(df), df[["Latitude", "Longitude"]].dropna().shape[0])
    return df


# AssetType value -> {"count": n, "included": bool}, from the last load. Served by /admin/asset-types.
_asset_type_stats: dict = {}


def is_residential_asset_type(value) -> bool:
    """True when an AssetType counts as residential (blank / unknown types are kept)."""
    text = str(value or "").strip().lower()
    if not text or text in ("nan", "none", "null"):
        return True
    if settings.RESIDENTIAL_ASSET_TYPES:
        return text in settings.RESIDENTIAL_ASSET_TYPES
    for word in settings.NON_RESIDENTIAL_ASSET_KEYWORDS:
        if re.search(rf"\b{re.escape(word)}\b", text):
            return False
    return True


def _residential_only(df: pd.DataFrame) -> pd.DataFrame:
    global _asset_type_stats
    def as_text(v) -> str:
        if v is None or (isinstance(v, float) and v != v):
            return ""
        text = str(v).strip()
        return "" if text.lower() in ("nan", "none", "null", "<na>") else text

    types = df["AssetType"].map(as_text) if "AssetType" in df.columns else pd.Series([""] * len(df), index=df.index)
    keep = types.map(is_residential_asset_type) if settings.RESIDENTIAL_ONLY else pd.Series([True] * len(df), index=df.index)
    stats = {}
    for value, kept in zip(types.tolist(), keep.tolist()):
        label = value or "(blank)"
        entry = stats.setdefault(label, {"count": 0, "included": bool(kept)})
        entry["count"] += 1
    _asset_type_stats = stats
    dropped = int((~keep).sum())
    if dropped:
        logger.info("Residential only: dropped %d non-residential properties (%s)", dropped,
                    ", ".join(sorted(k for k, v in stats.items() if not v["included"])))
    return df[keep.values].reset_index(drop=True)


def asset_type_stats() -> dict:
    _cache.get()
    return {
        "residential_only": settings.RESIDENTIAL_ONLY,
        "allow_list": settings.RESIDENTIAL_ASSET_TYPES,
        "non_residential_keywords": settings.NON_RESIDENTIAL_ASSET_KEYWORDS,
        "asset_types": dict(sorted(_asset_type_stats.items(), key=lambda kv: -kv[1]["count"])),
    }


_cache = TTLCache(ttl_seconds=settings.CACHE_TTL_SECONDS, loader=_load_properties_from_db, name="properties")


def get_units_map(ym_from=None, ym_to=None) -> dict:
    return unit_service.get_units_map(ym_from, ym_to)


# ---------- What the user can see ----------
# The visual's Filter pane hides categories (by default everything that is not Residential). Searches use the same
# scope, otherwise the backend counts and picks properties the user cannot see.

_scope: contextvars.ContextVar = contextvars.ContextVar("property_scope", default=None)
UNSPECIFIED = "unspecified"


def _fold(value) -> str:
    text = "" if value is None or value != value else str(value).strip().lower()
    return "" if text in ("nan", "none", "null") else text


def set_scope(profit_centers: Optional[list] = None, asset_types: Optional[list] = None) -> None:
    """Limit searches of the current request to what the Filter pane shows. None = the default categories."""
    centers = settings.DEFAULT_PROFIT_CENTERS if profit_centers is None else profit_centers
    centers = {_fold(v) for v in centers}
    _scope.set({
        "ProfitCenterCategoryCurrent": None if not centers or "*" in centers else centers,
        "AssetType": {_fold(v) for v in asset_types} if asset_types else None,
    })


def _scope_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for column, allowed in (_scope.get() or {}).items():
        if allowed is None or column not in df.columns:
            continue
        values = df[column].map(_fold)
        if not (values != "").any():
            continue  # the column is not filled in this database, so it cannot restrict anything
        mask &= values.where(values != "", UNSPECIFIED).isin(allowed)
    return mask


def visible_keys() -> set:
    df = _frame()
    return set(df.loc[_scope_mask(df), "PropertyBizKey"].astype(str))


def get_all_properties(active_only: bool = False, force_refresh: bool = False, scoped: bool = True) -> pd.DataFrame:
    df = _cache.get(force_refresh=force_refresh)
    if active_only:
        df = df[df["PropertyStatus"].isin(settings.ACTIVE_STATUSES)]
    if scoped and _scope.get():
        df = df[_scope_mask(df)]
    return df.copy()


def _frame() -> pd.DataFrame:
    """The cached frame itself, NOT a copy. For read-only use; never mutate the result."""
    return _cache.get()


def get_by_bizkey(biz_key: str) -> Optional[dict]:
    df = _frame()
    match = df[df["PropertyBizKey"] == str(biz_key).strip()]
    if match.empty:
        return None
    return match.iloc[0].to_dict()


def get_many(keys: list) -> list:
    """Records for the given keys in the given order (one frame copy, unknown keys skipped)."""
    wanted = [str(k).strip() for k in keys]
    df = _frame()
    rows = df[df["PropertyBizKey"].isin(wanted)].drop_duplicates("PropertyBizKey")
    by_key = {str(r["PropertyBizKey"]): r for r in rows.to_dict(orient="records")}
    return [by_key[k] for k in wanted if k in by_key]


def name_lookup() -> dict:
    df = _frame()
    return dict(zip(df["PropertyBizKey"].astype(str), df["PropertyName"].astype(str)))


# Words that appear in many property names and say nothing about WHICH property is meant.
# "ganga apartment" must not match "Lotus Apartments" just because of the shared generic word.
_GENERIC_TOKENS = {
    "apartment", "apartments", "apt", "apts", "the", "at", "of", "and", "on", "in", "by",
    "residence", "residences", "residential", "villa", "villas", "homes", "home", "living",
    "community", "communities", "property", "properties", "place", "flats", "flat",
    "condo", "condos", "townhomes", "townhome", "lofts", "loft", "village", "estates", "estate",
}
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")


def _tokens(value) -> list:
    return [t for t in _TOKEN_SPLIT.split(str(value or "").lower()) if t]


def _is_generic(token: str) -> bool:
    if token in _GENERIC_TOKENS:
        return True
    # "apartmnts", "apartmentz" and similar typos of a generic word are still generic.
    return len(token) >= 6 and any(
        len(g) >= 6 and difflib.SequenceMatcher(None, token, g).ratio() >= 0.85 for g in _GENERIC_TOKENS
    )


def _distinctive(tokens: list) -> list:
    core = [t for t in tokens if not _is_generic(t)]
    return core or tokens


def _edits(a: str, b: str) -> int:
    """Typing mistakes between two words; two swapped neighbouring letters count as one ("twon" / "town")."""
    before, row = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            cost = min(row[j] + 1, current[j - 1] + 1, row[j - 1] + (ca != cb))
            if before is not None and i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cost = min(cost, before[j - 2] + 1)
            current.append(cost)
        before, row = row, current
    return row[-1]


def _token_close(a: str, b: str) -> bool:
    """Same word, allowing a small typo. Numbers and very short words must match exactly."""
    if a == b:
        return True
    if min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > 2 or any(c.isdigit() for c in a + b):
        return False
    if min(len(a), len(b)) == 4:
        return sorted(a) == sorted(b) and _edits(a, b) == 1  # "twon" is "town", but "lane" is not "lake"
    return _edits(a, b) <= (2 if min(len(a), len(b)) >= 8 else 1)


def _fuzzy_name_matches(query: str, df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Typo-tolerant match that never lets a generic shared word stand in for the real name.

    Every distinctive word the user typed must match a distinctive word of the property name
    (exactly, or within one small typo). One wrong distinctive word rejects the property.
    """
    wanted = _distinctive(_tokens(query))
    if not wanted:
        return df.iloc[0:0]
    scored = []
    for idx, name in df["PropertyName"].items():
        have = _distinctive(_tokens(name))
        if not have:
            continue
        total = 0.0
        for w in wanted:
            best = max((difflib.SequenceMatcher(None, w, h).ratio() for h in have if _token_close(w, h)), default=0.0)
            if best == 0.0:
                total = 0.0
                break
            total += best
        if total:
            scored.append((total / len(wanted), idx))
    if not scored:
        return df.iloc[0:0]
    scored.sort(key=lambda x: -x[0])
    return df.loc[[i for _, i in scored[:limit]]]


def _best_first(df: pd.DataFrame) -> pd.DataFrame:
    """Several records can share a name: one the user can see and that is active comes first."""
    if len(df) < 2:
        return df
    hidden = ~_scope_mask(df)
    inactive = ~df["PropertyStatus"].isin(settings.ACTIVE_STATUSES)
    order = (hidden.astype(int) * 2 + inactive.astype(int)).sort_values(kind="mergesort").index
    return df.loc[order]


def same_name(record: dict) -> list:
    """Other visible, active records with exactly the same name."""
    df = _frame()
    twins = df[(df["PropertyName"].str.lower() == str(record.get("PropertyName")).lower())
               & (df["PropertyBizKey"] != str(record.get("PropertyBizKey")))
               & df["PropertyStatus"].isin(settings.ACTIVE_STATUSES)]
    return twins[_scope_mask(twins)].to_dict(orient="records") if not twins.empty else []


def search_by_name(query: str, limit: int = 5, active_only: bool = False) -> list[dict]:
    df = get_all_properties(active_only=True, scoped=False) if active_only else _frame()
    query_norm = (query or "").strip().lower()
    if not query_norm:
        return []

    names = df["PropertyName"].str.lower()

    exact = df[names == query_norm]
    if not exact.empty:
        return _best_first(exact).head(limit).to_dict(orient="records")

    substring = df[names.str.contains(query_norm, na=False, regex=False)]
    if not substring.empty:
        return _best_first(substring).head(limit).to_dict(orient="records")

    # Same name written with different punctuation/spacing ("Lake-View" vs "Lake View").
    canon_q = re.sub(r"[^a-z0-9]", "", query_norm)
    if canon_q:
        canon = df[names.str.replace(r"[^a-z0-9]", "", regex=True) == canon_q]
        if not canon.empty:
            return _best_first(canon).head(limit).to_dict(orient="records")

    fuzzy = _fuzzy_name_matches(query, df, limit)
    return fuzzy.to_dict(orient="records") if not fuzzy.empty else []


def refresh_now():
    unit_service.refresh()
    return get_all_properties(force_refresh=True)
