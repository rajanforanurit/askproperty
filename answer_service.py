"""Answers "which", "why", "how many" and "how much" in words, calculated from the same figures as the tables.

No language model writes these sentences: every number is computed here from the expense report, the unit data and
the property table, so an answer can always be checked against the screen.
"""
import contextvars
import logging
from typing import Optional

import pandas as pd

import financial_service
import followup_service
import property_service
import unit_service

logger = logging.getLogger(__name__)

EXPENSES = set(financial_service.ALL_LINE_KEYS) | {g["key"] for g in financial_service.EXPENSE_GROUPS} | {financial_service.GRAND_TOTAL_KEY}
LABELS = {**followup_service.EXPENSE_LABELS, "units": "units", "occupancy_pct": "occupancy", "YearBuilt": "year built", "distance_miles": "distance"}
MAX_EXPENSE_KEYS = 600
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# The months the expense report on screen covers for this request: named in the question, else chosen in the Filter pane.
_period: contextvars.ContextVar = contextvars.ContextVar("expense_period", default=None)


def set_period(period: Optional[tuple]) -> None:
    _period.set(period)


def current_period() -> Optional[tuple]:
    return _period.get()


def is_expense(measure: Optional[str]) -> bool:
    return measure in EXPENSES


def month(ym: int) -> str:
    return f"{_MONTHS[ym % 100 - 1]} {ym // 100}"


def period_text(period: Optional[dict]) -> str:
    if not period:
        return ""
    a, b = period["year_month_from"], period["year_month_to"]
    return month(a) if a == b else f"{month(a)} to {month(b)}"


def expense_matrix(keys: list, view: str = "actual", period: Optional[tuple] = None) -> Optional[dict]:
    """{"period", "lines": {line: {key: (actual, budget)}}, "units": {key: units}, "data": keys with figures}."""
    if not keys or len(keys) > MAX_EXPENSE_KEYS:
        return None
    period = period or current_period()
    try:
        report = financial_service.compare_financials(keys, view, *(period or (None, None)))
    except Exception as e:
        logger.warning("Expense figures for an answer are unavailable: %s", e)
        return None
    lines = {line["key"]: {k: (v.get("actual", 0.0), v.get("budget", 0.0)) for k, v in line["values"].items()} for line in report["line_items"]}
    return {
        "period": report["period"], "lines": lines,
        "units": {str(p["PropertyBizKey"]): p.get("Units") for p in report["properties"]},
        "data": [str(p["PropertyBizKey"]) for p in report["properties"] if p.get("has_data")],
    }


def _line_values(matrix: dict, measure: str, per_unit: bool, which: int = 0) -> dict:
    out = {}
    for key in matrix["data"]:
        amount, units = matrix["lines"][measure][key][which], matrix["units"].get(key)
        if per_unit:
            if units and units > 0:
                out[key] = amount / units
        else:
            out[key] = amount
    return out


def values_for(keys: list, measure: str, per_unit: bool = True, period: Optional[tuple] = None, records: Optional[list] = None) -> dict:
    """{key: value} of one measure. Properties without that figure are left out."""
    keys = [str(k) for k in keys]
    if is_expense(measure):
        matrix = expense_matrix(keys, "actual", period)
        return _line_values(matrix, measure, per_unit) if matrix else {}
    if measure in ("units", "occupancy_pct"):
        frame, _ = unit_service.get_period_metrics()
        column = "Units" if measure == "units" else "OccupancyPct"
        found = dict(zip(frame["PropertyBizKey"].astype(str), frame[column])) if not frame.empty else {}
        return {k: float(found[k]) for k in keys if k in found and pd.notna(found[k]) and found[k] > 0}
    out = {}
    for record in records if records is not None else property_service.get_many(keys):
        value = record.get(measure)
        try:
            if value is not None and float(value) == float(value):
                out[str(record["PropertyBizKey"])] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def _show(measure: str, value: float, per_unit: bool) -> str:
    if is_expense(measure):
        return f"{'-' if value < 0 else ''}${abs(value):,.0f}" + (" per unit" if per_unit else "")
    if measure == "units":
        return f"{value:,.0f} units"
    if measure == "occupancy_pct":
        return f"{value:.1f}%"
    if measure == "distance_miles":
        return f"{value:g} miles"
    return f"{value:.0f}"


def _count(n: int) -> str:
    return "1 property" if n == 1 else f"{n} properties"


def _missing(keys: list, values: dict) -> str:
    n = len(keys) - len(values)
    return f" {_count(n).capitalize()} without this figure {'was' if n == 1 else 'were'} left out." if n else ""


def _extreme(ask: dict, records: list, names: dict, period) -> Optional[str]:
    measure, per_unit = ask["measure"], ask.get("per_unit", True) and is_expense(ask["measure"])
    keys = list(names)
    values = values_for(keys, measure, per_unit, period, records)
    if not values:
        return None
    ranked = sorted(values.items(), key=lambda kv: kv[1], reverse=ask.get("direction") != "asc")
    best, top = ranked[0]
    ties = [names[k] for k, v in ranked[1:] if v == top]
    who = names[best] if not ties else f"{names[best]} and {ties[0]}" if len(ties) == 1 else f"{names[best]} and {len(ties)} others"
    low = ask.get("direction") == "asc"
    shown = _show(measure, top, per_unit)
    verb = "have" if ties else "has"
    if measure == "YearBuilt":
        text = f"{who} {'are' if ties else 'is'} the {'oldest' if low else 'newest'}, built in {shown}"
    elif measure == "distance_miles":
        text = f"{who} {'are' if ties else 'is'} the {'closest' if low else 'farthest'}, at {shown}"
    elif measure == "units":
        text = f"{who} {verb} the {'fewest' if low else 'most'} units: {top:,.0f}"
    else:
        text = f"{who} {verb} the {'lowest' if low else 'highest'} {LABELS[measure]}: {shown}"
    rest = [(names[k], v) for k, v in ranked if names[k] != names[best] and v != top][:2]
    if is_expense(measure):
        text += _over(period, keys)
    if rest:
        text += ". Next: " + " and ".join(f"{n} ({_show(measure, v, per_unit)})" for n, v in rest)
    return text + "." + _missing(keys, values)


def _over(period, keys) -> str:
    resolved = financial_service._resolve_period(keys, *(period or current_period() or (None, None)), "actual")
    return f", {period_text({'year_month_from': resolved[0], 'year_month_to': resolved[1]})}" if resolved else ""


def _average(ask: dict, records: list, names: dict, period, total: bool) -> Optional[str]:
    measure, keys = ask["measure"], list(names)
    about = ask.get("property_key")
    if is_expense(measure):
        matrix = expense_matrix(keys, "actual", period)
        if not matrix or not matrix["data"]:
            return None
        when = period_text(matrix["period"])
        amounts = _line_values(matrix, measure, False)
        if about in amounts:
            units = matrix["units"].get(about)
            each = f", or ${amounts[about] / units:,.0f} per unit" if units else ""
            return f"{names[about]} spent ${amounts[about]:,.0f} on {LABELS[measure]}{each} ({when})."
        if total or not ask.get("per_unit", True):
            value = sum(amounts.values())
            figure = f"Total {LABELS[measure]} for the {_count(len(amounts))}: ${value:,.0f}" if total else \
                f"Average {LABELS[measure]} across the {_count(len(amounts))}: ${value / len(amounts):,.0f} per property"
            return f"{figure} ({when}).{_missing(keys, amounts)}"
        rates = _line_values(matrix, measure, True)
        if not rates:
            return None
        units = sum(matrix["units"][k] for k in rates)
        weighted = sum(amounts[k] for k in rates) / units
        return (f"Average {LABELS[measure]} across the {_count(len(rates))}: ${weighted:,.0f} per unit ({when}). "
                f"That is ${sum(amounts[k] for k in rates):,.0f} over {units:,.0f} units, and it ranges from "
                f"${min(rates.values()):,.0f} ({names[min(rates, key=rates.get)]}) to ${max(rates.values()):,.0f} ({names[max(rates, key=rates.get)]})."
                f"{_missing(keys, rates)}")
    values = values_for(keys, measure, False, period, records)
    if about in values:
        return f"{names[about]}: {_show(measure, values[about], False)}."
    if not values:
        return None
    if total:
        return f"The {_count(len(values))} have {_show(measure, sum(values.values()), False)} in total.{_missing(keys, values)}" if measure == "units" else None
    return f"Average {LABELS[measure]} across the {_count(len(values))}: {_show(measure, sum(values.values()) / len(values), False)}.{_missing(keys, values)}"


def _why(ask: dict, records: list, names: dict, period) -> Optional[str]:
    """Which expense lines make a property differ from the others. It reports differences, it does not guess causes."""
    keys = list(names)
    matrix = expense_matrix(keys, "actual", period)
    measure = ask["measure"] if is_expense(ask["measure"]) else financial_service.GRAND_TOTAL_KEY
    rates = _line_values(matrix, measure, True) if matrix else {}
    if len(rates) < 2:
        return None
    cheap = ask.get("direction") == "asc"
    about = ask.get("property_key") if ask.get("property_key") in rates else (min if cheap else max)(rates, key=rates.get)
    others = [k for k in rates if k != about]
    units = sum(matrix["units"][k] for k in others)
    peer = lambda line: sum(matrix["lines"][line][k][0] for k in others) / units
    own = lambda line: matrix["lines"][line][about][0] / matrix["units"][about]
    base, mine = peer(measure), rates[about]
    gap = mine - base
    share = f" ({abs(gap) / abs(base) * 100:.0f}% {'higher' if gap > 0 else 'lower'})" if base else ""
    group = next((g for g in financial_service.EXPENSE_GROUPS if g["key"] == measure), None)
    text = (f"{names[about]} spends ${mine:,.0f} per unit on {LABELS[measure]}, against ${base:,.0f} for the other "
            f"{_count(len(others))}{share}, {period_text(matrix['period'])}.")
    expected = gap < 0 if cheap else gap > 0
    if not expected and ask.get("property_key"):
        text = f"It isn't {'cheaper' if cheap else 'more expensive'}: " + text
    if measure in financial_service.ALL_LINE_KEYS:
        return text
    lines = [k for k, _ in group["items"]] if group else financial_service.ALL_LINE_KEYS
    diffs = sorted(((own(k) - peer(k), k) for k in lines), key=lambda d: d[0], reverse=gap > 0)
    drivers = [(d, k) for d, k in diffs if (d > 0) == (gap > 0) and abs(d) >= 1][:3]
    if drivers:
        text += " The biggest differences per unit: " + ", ".join(f"{LABELS[k]} {'+' if d > 0 else '-'}${abs(d):,.0f}" for d, k in drivers) + "."
    return text


def _groups(ask: dict) -> Optional[str]:
    df = property_service.get_all_properties(active_only=True)
    column = ask["group"]
    if column not in df.columns or df.empty:
        return None
    counts = df[column].dropna().astype(str).str.strip()
    counts = counts[counts != ""].value_counts()
    if counts.empty:
        return None
    if ask.get("direction") == "asc":
        counts = counts.sort_values(kind="mergesort")
    top = counts.head(5)
    label = {"Market": "market", "State": "state", "City": "city", "AssetType": "asset type"}[column]
    word = "fewest" if ask.get("direction") == "asc" else "most"
    text = f"{top.index[0]} is the {label} with the {word} properties: {top.iloc[0]} of {len(df)}."
    if len(top) > 1:
        text += " Next: " + ", ".join(f"{name} ({n})" for name, n in list(top.items())[1:]) + "."
    return text


def budget_summary(keys: list, period: Optional[tuple] = None) -> Optional[str]:
    matrix = expense_matrix(keys, "both", period)
    if not matrix or not matrix["data"]:
        return None
    names = property_service.name_lookup()
    pairs = {k: matrix["lines"][financial_service.GRAND_TOTAL_KEY][k] for k in matrix["data"]}
    actual, budget = sum(a for a, _ in pairs.values()), sum(b for _, b in pairs.values())
    when = period_text(matrix["period"])
    if not budget:
        return f"There are no budget figures for {'this property' if len(keys) == 1 else 'these properties'} for {when}, so only the actual expenses are shown."
    gap = actual - budget
    text = (f"Actual operating expenses for the {_count(len(pairs))} are ${actual:,.0f} against a budget of ${budget:,.0f}: "
            f"${abs(gap):,.0f} ({abs(gap) / abs(budget) * 100:.1f}%) {'over' if gap > 0 else 'under'} budget, {when}.")
    if len(pairs) > 1:
        over = {k: a - b for k, (a, b) in pairs.items() if b}
        worst = max(over, key=over.get)
        if over[worst] > 0:
            text += f" Furthest over: {names.get(worst, worst)}, by ${over[worst]:,.0f}."
    return text


def answer(ask: Optional[dict], records: list, period: Optional[tuple] = None, ctx: Optional[dict] = None) -> Optional[str]:
    """One or two sentences, or None when the figures to answer with are missing."""
    if not ask:
        return None
    kind = ask.get("kind")
    try:
        if kind == "memory":
            asked = (ctx or {}).get("asked") or []
            if not asked:
                return None
            question = asked[-1] if ask.get("which") == "last" else asked[0]
            return f"Your {'previous' if ask.get('which') == 'last' else 'first'} question was: “{question}”"
        if kind == "groups":
            return _groups(ask)
        names = {str(r["PropertyBizKey"]): str(r["PropertyName"]) for r in records}
        if not names:
            return None
        if kind == "count":
            refs = set((ctx or {}).get("reference_keys") or [])
            n, others = len(names), len([k for k in names if k not in refs])
            tail = f": {', '.join(names.values())}" if n <= 8 else ""
            if others != n:
                return f"{_count(n)} on screen, {others} without the reference property{tail}."
            return f"{_count(n)}{tail}."
        if kind == "extreme":
            return _extreme(ask, records, names, period)
        if kind in ("average", "total"):
            return _average(ask, records, names, period, kind == "total")
        if kind == "why":
            return _why(ask, records, names, period)
    except Exception:
        logger.exception("An answer could not be calculated: %s", ask)
    return None


def unavailable(ask: dict) -> str:
    label = LABELS.get(ask.get("measure"), "that figure")
    return f"I couldn't work out {label} for these properties because the data for it is missing. Here is the comparison."
