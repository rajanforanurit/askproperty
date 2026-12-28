import logging
import math
from typing import Any, Optional

import pandas as pd

import financial_service
import unit_service
from property_service import get_by_bizkey

logger = logging.getLogger(__name__)

HIDDEN_VALUE_FIELDS = ["ProfitCenterCategoryCurrent", "AverageDollarPerUnit"]

DEFAULT_COMPARISON_FIELDS = [
    "PropertyBizKey",
    "PropertyName",
    "City",
    "State",
    "Market",
    "AssetType",
    "PropertySizeCategory",
    "PropertyAgeBucket",
    "YearBuilt",
    "PropertyStatus",
    "ManagementCompany",
    "Latitude",
    "Longitude",
]


def _clean_value(value: Any) -> Any:
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass

    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None

    if hasattr(value, "isoformat"):
        return value.isoformat()

    return value


def _clean_record(record: dict) -> dict:
    return {key: _clean_value(val) for key, val in record.items()}


def financial_payload(
    biz_keys: list[str],
    view: Optional[str],
    ym_from: Optional[int] = None,
    ym_to: Optional[int] = None,
    top_accounts: Optional[int] = None,
) -> dict:
    view = financial_service.normalize_view(view)
    if not view:
        return {}

    keys = [str(k).strip() for k in biz_keys if str(k).strip()]
    if not keys:
        return {}

    try:
        if len(keys) == 1:
            data = financial_service.get_property_financials(keys[0], view, ym_from, ym_to, top_accounts)
        else:
            data = financial_service.compare_financials(keys, view, ym_from, ym_to, top_accounts)
    except ValueError:
        raise
    except Exception as e:
        logger.error("Financial lookup failed: %s", e)
        return {
            "view": view,
            "financials": None,
            "financials_error": "Financial data is temporarily unavailable.",
        }

    return {"view": view, "financials": data}


def build_comparison(
    biz_keys: list[str],
    fields: Optional[list[str]] = None,
    view: Optional[str] = None,
    ym_from: Optional[int] = None,
    ym_to: Optional[int] = None,
    top_accounts: Optional[int] = None,
) -> dict:
    include_units = not fields
    fields = fields or DEFAULT_COMPARISON_FIELDS
    try:
        units = unit_service.get_units_map(ym_from, ym_to) if include_units else {}
    except ValueError:
        units = unit_service.get_units_map() if include_units else {}
    rows = []
    not_found = []
    found_keys = []

    for key in biz_keys:
        record = get_by_bizkey(key)
        if record is None:
            not_found.append(key)
            continue
        record = _clean_record(record)
        found_keys.append(str(record["PropertyBizKey"]))
        row = {field: record.get(field) for field in fields}
        # Not a comparison column; the visual's Profit Center Category filter needs it on every row.
        for hidden in HIDDEN_VALUE_FIELDS:
            if hidden in record:
                row.setdefault(hidden, record[hidden])
        if include_units:
            row["Units"] = units.get(str(record["PropertyBizKey"]))
        rows.append(row)

    result = {
        "fields": fields + (["Units"] if include_units else []),
        "properties": rows,
        "not_found": not_found,
    }

    if view and found_keys:
        result.update(financial_payload(found_keys, view, ym_from, ym_to, top_accounts))

    return result
