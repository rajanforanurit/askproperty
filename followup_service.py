"""Understands follow-up questions with rules, before (and as a check on) the AI model.

Two uses:
  quick_intent()  reads a follow-up completely, or not at all. Every word must be explained by a rule; one unknown
                  word and the question goes to the AI model instead. Nothing is guessed, and "undo that" or
                  "sort by units" is answered without waiting for the model.
  enrich()        adds what is plainly written in the question but missing from the model's reading: the months,
                  a new distance, "budget", the figure that is asked for.

The rules only describe what is asked. Which properties match and every number come from the property data.
"""
import re
from datetime import date
from typing import Optional

import property_service
import query_service

# ------------------------------------------------------------------ what can be measured

# Order matters: "payroll expense" is payroll, "non-controllable" is not "controllable".
MEASURES = [
    ("payroll_expense", r"payroll(?: expenses?| costs?)?|salar(?:y|ies)|wages|staff(?:ing)? costs?"),
    ("insurance_expense", r"insurance(?: expenses?| costs?| premiums?)?"),
    ("re_tax", r"(?:real[ -]estate|property|re) tax(?:es)?|tax(?:es)?(?: expenses?| costs?)?"),
    ("utility_expense", r"utilit(?:y|ies)(?: expenses?| costs?| bills?)?"),
    ("repair_and_maint_expenses", r"repairs?(?: (?:and|&) maint(?:enance)?)?(?: expenses?| costs?)?|maintenance(?: expenses?| costs?)?"),
    ("administrative", r"admin(?:istrative|istration)?(?: expenses?| costs?)?"),
    ("advertising_promo", r"advertis(?:ing|ement)(?: promo)?(?: expenses?| costs?)?|marketing(?: expenses?| costs?| spend)?"),
    ("professional_fees", r"professional fees?"),
    ("total_noncontrollable_expenses", r"non[ -]?controllable(?: expenses?| costs?)?"),
    ("total_property_level_expenses", r"controllable(?: expenses?| costs?)?|property[ -]level(?: expenses?| costs?)?"),
    ("occupancy_pct", r"occupanc(?:y|ies)(?: rates?| percent(?:age)?)?|occupied"),
    ("YearBuilt", r"year built|construction year|building age"),
    ("distance_miles", r"distances?"),
    ("units", r"(?:number of |count of )?units?(?: counts?| numbers?)?|apartment counts?"),
    ("total_operating_expenses", r"(?:total )?(?:operating )?(?:expenses?|expenditures?|costs?|spend(?:ing)?)|opex|operating expenses?"),
]
EXPENSE_LABELS = {
    "payroll_expense": "payroll", "insurance_expense": "insurance", "re_tax": "real estate tax",
    "utility_expense": "utilities", "repair_and_maint_expenses": "repairs and maintenance",
    "administrative": "administrative expenses", "advertising_promo": "advertising",
    "professional_fees": "professional fees", "total_noncontrollable_expenses": "non-controllable expenses",
    "total_property_level_expenses": "controllable expenses", "total_operating_expenses": "operating expenses",
}
GROUPS = {"market": "Market", "state": "State", "city": "City", "asset type": "AssetType"}
# Words that carry both the figure and the direction: "the oldest", "the cheapest".
ADJECTIVES = {
    "oldest": ("YearBuilt", "asc"), "newest": ("YearBuilt", "desc"), "youngest": ("YearBuilt", "desc"),
    "largest": ("units", "desc"), "biggest": ("units", "desc"), "smallest": ("units", "asc"),
    "closest": ("distance_miles", "asc"), "nearest": ("distance_miles", "asc"),
    "farthest": ("distance_miles", "desc"), "furthest": ("distance_miles", "desc"),
    "most expensive": ("total_operating_expenses", "desc"), "costliest": ("total_operating_expenses", "desc"),
    "least expensive": ("total_operating_expenses", "asc"), "cheapest": ("total_operating_expenses", "asc"),
}
_ADJ = "|".join(sorted(ADJECTIVES, key=len, reverse=True))
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
        "ninth": 9, "tenth": 10, "last": -1}
_NUMBER = r"(?:\d{1,2}|" + "|".join(_NUM) + ")"
_THING = r"(?: ?(?:propert(?:y|ies)|ones?|rows?|comps?|buildings?|communit(?:y|ies)|assets?))?"

# Words that carry no meaning of their own. Everything else must be explained by a rule.
FILLER = set("""a an the and or of in on by to for with from at as is are was were be been it its this that these those they them their
i me my we our us you your please can could would will shall should now also then just only actually ok okay so well hey hi thanks
show display give get list tell see view find want need like make let lets do does did has have had put bring look
property properties one ones comp comps building buildings result results selection selected list table row rows screen
what whats which who whose how much many there here left remaining remain still per unit each every all any both same
than compare compared comparing comparison vs versus against between among across other others rest instead new
value values figure figures number amount amounts data report breakdown details more so very really about think""".split())


def _plain(text: str) -> str:
    text = str(text or "").lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\b(what|which|who|that|it|there|here|how)'s\b", r"\1 is", text)
    text = re.sub(r"(\d),(\d{3})\b", r"\1\2", text)
    return re.sub(r"\s+", " ", re.sub(r"[?!\"]|\.(?!\d)|,(?=\s|$)", " ", text)).strip()


class _Text:
    """The part of the question no rule has explained yet."""

    def __init__(self, text: str):
        self.rest = text

    def take(self, pattern: str):
        m = re.search(rf"(?<![\w-])(?:{pattern})(?![\w-])", self.rest)
        if m:
            self.rest = f"{self.rest[:m.start()]} | {self.rest[m.end():]}"
        return m

    def unexplained(self) -> list:
        return [w for w in re.findall(r"[a-z0-9$%'&./-]+", self.rest) if w not in FILLER]


# ------------------------------------------------------------------ months

_MONTHS = {m: i for i, names in enumerate([
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"), ("july", "jul"),
    ("august", "aug"), ("september", "sept", "sep"), ("october", "oct"), ("november", "nov"), ("december", "dec")], 1) for m in names}
_M = "(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + ")"
_Y = r"(20\d\d)"
_TO = r"\s*(?:to|through|thru|until|till|-|\u2013|and)\s*"
_IN = r"(?:(?:in|for|from|during|between|of|over) )?(?:the )?"


def _shift(ym: int, months: int) -> int:
    index = (ym // 100) * 12 + ym % 100 - 1 + months
    return index // 12 * 100 + index % 12 + 1


def _last_closed() -> int:
    try:
        import financial_service
        closed = financial_service.last_closed_month([], "actual")
        if closed:
            return closed
    except Exception:
        pass
    today = date.today()
    return _shift(today.year * 100 + today.month, -1)


def _take_period(t: _Text) -> Optional[tuple]:
    m = t.take(_IN + _M + r" " + _Y + _TO + _M + r" " + _Y)
    if m:
        found = int(m[2]) * 100 + _MONTHS[m[1]], int(m[4]) * 100 + _MONTHS[m[3]]
        return min(found), max(found)
    m = t.take(_IN + _M + _TO + _M + r" " + _Y)
    if m:
        year, start, end = int(m[3]), _MONTHS[m[1]], _MONTHS[m[2]]
        return (year if start <= end else year - 1) * 100 + start, year * 100 + end
    m = t.take(_IN + r"(?:q([1-4])|(first|second|third|fourth) quarter)(?: of)? " + _Y)
    if m:
        q = int(m[1]) if m[1] else _ORD[m[2]]
        return int(m[3]) * 100 + q * 3 - 2, int(m[3]) * 100 + q * 3
    m = t.take(_IN + r"(first|second) half(?: of)? " + _Y)
    if m:
        year = int(m[2]) * 100
        return (year + 1, year + 6) if m[1] == "first" else (year + 7, year + 12)
    m = t.take(_IN + _M + r" " + _Y)
    if m:
        ym = int(m[2]) * 100 + _MONTHS[m[1]]
        return ym, ym
    if t.take(_IN + r"(?:year[ -]to[ -]date|ytd|this year)"):
        last = _last_closed()
        return last // 100 * 100 + 1, last
    if t.take(_IN + r"last (?:calendar |full )?year"):
        last = _last_closed()
        year = last // 100 if last % 100 == 12 else last // 100 - 1
        return year * 100 + 1, year * 100 + 12
    m = t.take(_IN + r"(?:last|past|trailing|previous) (\d{1,2}|" + "|".join(_NUM) + r") months")
    if m:
        n = int(m[1]) if m[1].isdigit() else _NUM[m[1]]
        last = _last_closed()
        return _shift(last, 1 - max(1, min(n, 60))), last
    # A bare year is a period only next to an expense word: "built after 2015" is not one.
    if re.search(r"\b(expenses?|costs?|budgets?|actuals?|spend|opex|payroll|insurance|tax(?:es)?|utilit)", t.rest):
        m = t.take(r"(?:in|for|during) " + _Y) or (None if re.search(r"\b(built|constructed|year)\b", t.rest) else t.take(_Y))
        if m:
            return int(m[1]) * 100 + 1, int(m[1]) * 100 + 12
    return None


def parse_period(query: str) -> Optional[tuple]:
    return _take_period(_Text(_plain(query)))


# ------------------------------------------------------------------ pieces of a question

_BUDGET = (r"(?:budget(?:ed|s)?|actuals?)(?: (?:expenses?|costs?))?\s*(?:vs\.?|versus|and|against|compared (?:to|with)|to|with|/|-)\s*"
           r"(?:the )?(?:actuals?|budget(?:ed|s)?)(?: (?:expenses?|costs?))?|(?:over|under|within) (?:the )?budget|(?:budget )?variances?|budget(?:ed|s)?(?: (?:expenses?|costs?))?")


def _take_view(t: _Text) -> Optional[str]:
    if t.take(_BUDGET):
        return "both"
    return "actual" if t.take(r"actuals?(?: (?:only|expenses?|costs?))?") else None


def _take_radius(t: _Text) -> Optional[float]:
    m = t.take(r"(?:(?:within|inside|in|to|at|up to|under|try|use|a|radius of|expand(?: it| the radius)?(?: to)?|"
               r"(?:increase|decrease|reduce|change|widen|set|extend)(?: it| the (?:radius|distance|search))?(?: to)?) )*"
               r"(\d{1,3}(?:\.\d+)?)[ -]?(?:mi|miles?)(?: radius| away| around(?: it)?| range)?")
    return float(m[1]) if m and 0 < float(m[1]) <= 500 else None


_CMP = [
    (r"(?:more|greater|larger|bigger|higher) than|over|above|exceeding|>", "gt"),
    (r"at least|minimum(?: of)?|min|>=", "gte"),
    (r"(?:less|fewer|smaller|lower) than|under|below|<", "lt"),
    (r"at most|no more than|maximum(?: of)?|max|up to|<=", "lte"),
]
_WITH = r"(?:(?:with|having|that have|which have|whose|has|have) )?(?:the )?"


def _take_conditions(t: _Text) -> tuple:
    constraints, metrics = [], []
    m = t.take(_WITH + r"between (\d{1,5}) (?:and|to) (\d{1,5}) units?")
    if m:
        metrics.append({"metric": "units", "op": "between", "value": sorted([int(m[1]), int(m[2])]), "basis": "absolute"})
    for words, op in _CMP:
        m = t.take(_WITH + rf"(?:{words}) (\d{{1,5}}) units?") or t.take(_WITH + rf"(?:unit count|units?)(?: is| are)? (?:{words}) (\d{{1,5}})")
        if m:
            metrics.append({"metric": "units", "op": op, "value": int(m[1]), "basis": "absolute"})
    m = t.take(_WITH + r"(\d{1,5})\+ units?|(\d{1,5}) or more units?")
    if m:
        metrics.append({"metric": "units", "op": "gte", "value": int(m[1] or m[2]), "basis": "absolute"})
    built = r"(?:that (?:are|were) |which (?:are|were) )?(?:built|constructed|year built)(?: is| are)?"
    m = t.take(built + r" between " + r"((?:19|20)\d\d) (?:and|to) ((?:19|20)\d\d)")
    if m:
        constraints.append({"field": "YearBuilt", "op": "between", "value": sorted([int(m[1]), int(m[2])])})
    for words, op in [("after|later than|newer than", "gt"), ("since|from|in or after", "gte"),
                      ("before|earlier than|prior to|older than", "lt"), ("in or before|up to|until", "lte"), ("in", "eq")]:
        m = t.take(built + rf" (?:{words}) ((?:19|20)\d\d)") or (t.take(rf"(?:{words}) ((?:19|20)\d\d)") if "er than" in words else None)
        if m:
            constraints.append({"field": "YearBuilt", "op": op, "value": int(m[1])})
    values = _asset_types()
    if values:
        named = "|".join(re.escape(v.lower()) for v in values)
        keep = rf"({named})(?: (?:ones|propert(?:y|ies)|assets?|housing))?"
        m = t.take(r"(?:exclude|excluding|without|no|not|remove|drop|except)(?: the| all| any)*(?: ones that are)? " + keep)
        if m:
            constraints.append({"field": "AssetType", "op": "ne", "value": values[m[1]]})
        else:
            m = t.take(keep)
            if m:
                constraints.append({"field": "AssetType", "op": "eq", "value": values[m[1]]})
    return constraints, metrics


def _asset_types() -> dict:
    try:
        column = property_service._frame()["AssetType"].dropna().astype(str).str.strip()
        return {v.lower(): v for v in column.unique() if v}
    except Exception:
        return {}


def _take_measure(t: _Text) -> Optional[str]:
    for key, pattern in MEASURES:
        if t.take(pattern):
            return key
    return None


_HIGH = r"highest|most|greatest|maximum|max|top"
_LOW = r"lowest|least|fewest|minimum|min"


def _take_sort(t: _Text) -> Optional[dict]:
    m = t.take(rf"({_ADJ}|{_HIGH}|{_LOW}) (?:ones? |propert(?:y|ies) )?(?:first|on top|at the top)")
    first = m[1] if m else None
    asked = t.take(r"(?:re-?)?(?:sort|order|rank|arrange)(?:ed|ing)?(?: (?:them|these|those|it|the (?:list|results|properties)|by))*")
    if not (first or asked):
        return None
    metric = _take_measure(t)
    direction = None
    if t.take(r"ascending|asc|low(?:est)? to high(?:est)?|smallest to largest|oldest to newest"):
        direction = "asc"
    elif t.take(r"descending|desc|high(?:est)? to low(?:est)?|largest to smallest|newest to oldest"):
        direction = "desc"
    if metric is None and not first and t.take(r"size"):
        metric = "units"
    if metric is None and not first and t.take(r"age"):
        metric, direction = "YearBuilt", direction or "asc"
    if metric is None and not first and t.take(r"names?|alphabetical(?:ly)?"):
        metric, direction = "PropertyName", direction or "asc"
    if first in ADJECTIVES:
        implied, way = ADJECTIVES[first]
        metric, direction = metric or implied, direction or way
    elif first:
        direction = direction or ("desc" if re.fullmatch(_HIGH, first) else "asc")
    if metric is None:
        return None
    return {"metric": metric, "direction": direction or ("asc" if metric in ("distance_miles", "PropertyName") else "desc")}


def _take_question(t: _Text) -> Optional[dict]:
    """The figure that is asked for: {"kind", "measure", "direction", "per_unit", "group"}."""
    text = t.rest
    m = re.search(r"\b(market|state|cit(?:y|ies)|asset type)s?\b", text)
    if m and re.search(r"\b(which|what|how many)\b", text):
        if re.search(rf"\b({_HIGH}|{_LOW})\b", text) or re.search(r"\b(per|by|in each) (?:market|state|city|asset type)\b", text):
            word = "city" if m[1].startswith("cit") else m[1]
            low = t.take(_LOW) is not None
            t.take(_HIGH)
            t.take(r"markets?|states?|cit(?:y|ies)|asset types?")
            t.take(r"concentrat(?:ed|ion)")
            if _Text(t.rest).take(r"units?"):
                return None  # "which market has the most units" adds up units, which this does not do
            return {"kind": "groups", "group": GROUPS[word], "direction": "asc" if low else "desc"}
    per_unit = False if re.search(r"\b(total|in total|overall|altogether|combined|dollar amount)\b", text) else True
    if re.search(r"\bhow many\b", text) and not re.search(r"\bunits?\b", text):
        t.take(r"how many")
        return {"kind": "count"}
    if re.search(r"\bhow many\b.*\bunits?\b", text):
        t.take(r"units?")
        t.take(r"total|in total|altogether|combined|overall")
        return {"kind": "total", "measure": "units", "per_unit": False}
    asks = re.match(rf"(?:the )?(?:{_ADJ}|{_HIGH}|{_LOW}|average|total)\b", text) or re.search(r"\b(which|what|who|whose|how much|how|tell me|give me|show me|is|are)\b", text)
    if re.search(r"\b(why|how come|reasons?|explain)\b", text):
        t.take(r"why|how come|(?:what is the )?reasons?|explain")
        way = "asc" if t.take(r"(?:so |much )?(?:cheap(?:er)?|low(?:er)?|less(?: expensive)?)") else "desc"
        t.take(r"(?:so |much )?(?:expensive|high(?:er)?|costly)")
        return {"kind": "why", "measure": _take_measure(t) or "total_operating_expenses", "per_unit": True, "direction": way}
    if re.search(r"\b(average|avg|mean|on average)\b", text) and asks:
        t.take(r"on average|average|avg|mean")
        measure = _take_measure(t)
        return {"kind": "average", "measure": measure, "per_unit": per_unit} if measure else None
    m = re.search(rf"\b({_ADJ}|{_HIGH}|{_LOW})\b", text)
    if m and asks:
        word = m[1]
        t.take(re.escape(word))
        measure = _take_measure(t)
        if word in ADJECTIVES:
            implied, way = ADJECTIVES[word]
            return {"kind": "extreme", "measure": measure or implied, "direction": way, "per_unit": per_unit}
        t.take("total|overall|in total")
        if measure:
            return {"kind": "extreme", "measure": measure, "per_unit": per_unit, "direction": "desc" if re.fullmatch(_HIGH, word) else "asc"}
        return None
    if re.search(r"\b(total|sum|combined|altogether|overall)\b", text) and asks:
        t.take(r"in total|total|sum|combined|altogether|overall")
        measure = _take_measure(t)
        return {"kind": "total", "measure": measure, "per_unit": False} if measure else None
    return None


def _value_question(t: _Text) -> Optional[dict]:
    """"What is the payroll of Botanica?": one figure of one property."""
    if not re.search(r"\b(what|how much|how high|tell me|show me|give me)\b", t.rest):
        return None
    measure = _take_measure(t)
    return {"kind": "average", "measure": measure, "per_unit": True} if measure else None


# ------------------------------------------------------------------ "the second one", "the oldest", "the first three"

def _numbered(word: str) -> int:
    return int(word) if word.isdigit() else _NUM[word]


def _measure_values(records: list, measure: str, period: Optional[tuple]) -> dict:
    import answer_service
    return answer_service.values_for([str(r["PropertyBizKey"]) for r in records], measure, True, period, records)


def describe_target(text: str, screen: list, protected: set, period: Optional[tuple] = None) -> Optional[list]:
    """Property ids for a position or superlative, None when the text is something else (a name, for example).
    `screen` holds the property records in the order the user sees them."""
    t = re.sub(r"\s+(?:in|on|from|of) (?:the |this |that )?(?:list|table|screen|selection|results?|these|those|them)$", "", _plain(text))
    t = re.sub(r"^(?:the )?(?:properties|property|ones|one) (?:with|that has|having) ", "", t)
    t = re.sub(r"^(?:the|only|just)\s+", "", t).strip()
    keys = [str(r["PropertyBizKey"]) for r in screen]
    free = [r for r in screen if str(r["PropertyBizKey"]) not in protected]
    m = re.fullmatch(rf"(first|top|last|bottom) ({_NUMBER}){_THING}|({_NUMBER}) (first|last){_THING}", t)
    if m:
        n, side = _numbered(m[2] or m[3]), m[1] or m[4]
        return keys[:n] if side in ("first", "top") else keys[-n:]
    m = re.fullmatch(rf"({'|'.join(_ORD)}|\d{{1,2}}(?:st|nd|rd|th)|(?:number|no|row|#) ?\d{{1,2}}){_THING}", t)
    if m:
        word = m[1]
        index = _ORD[word] if word in _ORD else int(re.sub(r"\D", "", word))
        position = index - 1 if index > 0 else len(keys) - 1
        return [keys[position]] if 0 <= position < len(keys) else []
    measure = direction = None
    count = 1
    m = re.fullmatch(rf"(?:({_NUMBER}) )?({_ADJ}){_THING}", t)
    if m:
        count = _numbered(m[1]) if m[1] else 1
        measure, direction = ADJECTIVES[m[2]]
    else:
        m = re.match(rf"({_HIGH}|{_LOW}) ", t)
        if m:
            rest = _Text(t[m.end():])
            measure = _take_measure(rest)
            direction = "desc" if re.fullmatch(_HIGH, m[1]) else "asc"
            if measure is None or rest.unexplained():
                return None
    if measure is None:
        return None
    values = _measure_values(free, measure, period)
    ranked = sorted((r for r in free if values.get(str(r["PropertyBizKey"])) is not None),
                    key=lambda r: values[str(r["PropertyBizKey"])], reverse=direction == "desc")
    return [str(r["PropertyBizKey"]) for r in ranked[:count]]


def _split(text: str) -> list:
    return [p.strip() for p in re.split(r"\s*(?:,|;|&|\band also\b|\bas well as\b|\band\b)\s*", text) if p.strip()]


_NAME_NOISE = re.compile(r"^(?:(?:the|property|properties|also|both|only|just)\s+)+|\s+(?:property|properties|too|as well|again|please|"
                         r"(?:from|in|to|into|on) (?:the |this |that |my )?(?:list|comparison|selection|results?|table|map|screen))$")


def _exact_name(text: str, preferred: dict, universe: dict) -> Optional[str]:
    """The one property with exactly this name. Similar names are left to the full name matching."""
    import selection_service
    wanted = text
    while True:
        shorter = _NAME_NOISE.sub("", wanted).strip()
        if shorter == wanted or not shorter:
            break
        wanted = shorter
    mention = selection_service.tokens(wanted)
    if not mention:
        return None
    for names in (preferred, universe):
        hits = [k for k, n in names.items() if selection_service.tokens(n) == mention]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            visible = [k for k in hits if k in property_service.visible_keys()]
            return visible[0] if len(visible) == 1 else None
    return None


def _targets(text: str, screen: list, protected: set, names: dict, period) -> Optional[list]:
    """Every property the text points to, or None when any part of it is not completely clear."""
    on_screen = {str(r["PropertyBizKey"]): str(r["PropertyName"]) for r in screen}
    whole = _exact_name(text, on_screen, names)  # a name may itself contain "and" or "&"
    if whole:
        return [whole]
    found = []
    for part in _split(text):
        keys = describe_target(part, screen, protected, period)
        if keys is None:
            key = _exact_name(part, on_screen, names)
            keys = [key] if key else []
        if not keys:
            return None
        found += [k for k in keys if k not in found]
    return found or None


def mentioned(query: str, screen: list) -> Optional[dict]:
    """The property on screen the question is about, from its name or a word only that property has ("Ethos", "7575")."""
    import selection_service
    words = selection_service.tokens(_plain(query))
    names = [(r, selection_service.tokens(r["PropertyName"])) for r in screen]
    whole = [r for r, n in names if n and selection_service._contiguous(n, words)]
    if whole:
        return max(whole, key=lambda r: len(str(r["PropertyName"])))
    common = FILLER | property_service._GENERIC_TOKENS
    hits = []
    for r, n in names:
        own = [w for w in n if w not in common and len(w) > 2 and sum(w in other for _, other in names) == 1]
        if any(w in words for w in own):
            hits.append(r)
    return hits[0] if len(hits) == 1 else None


# ------------------------------------------------------------------ reading a whole follow-up

def _result(**values) -> dict:
    import ai_service
    return {**ai_service._empty_result(), "quick": True, "intent": "list", "context_ref": "results", "new_topic": False, **values}


_UNDO = re.compile(r"(?:please )?(?:(?:can|could) you )?(?:undo|revert|take back|go back|step back)(?: (?:that|this|it|the last (?:one|step|change|action)|"
                   r"one step|a step|my last (?:change|step)|to (?:the )?(?:previous|last|earlier) (?:one|step|results?|list|selection|answer|question)))*(?: please)?"
                   r"|(?:show )?(?:the )?previous (?:results?|list|selection|answer)")
_RESET = re.compile(r"(?:please )?(?:start (?:over|again)|reset(?: (?:it|that|everything|all|the (?:list|selection|filters?|results?)))?|"
                    r"(?:remove|clear) (?:all )?(?:the )?filters?|(?:actually )?(?:go back to|back to|restore|show(?: me)?) (?:the )?"
                    r"(?:original|initial|full|complete|first)(?: \w+)? ?(?:list|results?|selection|search|properties)?(?: again)?|show (?:me )?everything(?: again)?)(?: please)?")
_FIRST_Q = re.compile(r"(?:what|which)(?: was| is| were)? (?:my|the) (?:very )?(first|original|initial|last|previous) question(?: i asked)?|"
                      r"what did i (?:first ask|ask (?:you )?(first|before|last|earlier|previously|at the start|in the beginning))|what did i ask")
_REMOVE = re.compile(r"(?:please )?(?:also |now |then )?(?:remove|drop|delete|take out|take off|exclude|leave out|get rid of|deselect|untick) (.+)")
_ADD = re.compile(r"(?:please )?(?:also |now |then )?(?:add|include|bring in|bring back|put back|select|tick) (?:back )?(.+)")
_KEEP = re.compile(r"(?:please )?(?:now |then )?(?:(?:keep|show|compare|leave)(?: me)?(?: only| just)|(?:only|just) (?:keep|show|compare)|compare|keep) (.+)")


def quick_intent(query: str, ctx: Optional[dict], screen: list, names: dict) -> Optional[dict]:
    """The complete meaning of a follow-up, or None when a rule does not explain every word of it."""
    if not ctx or len(query or "") > 240:
        return None
    text = _plain(query)
    protected = set(ctx["reference_keys"])
    period = ((ctx.get("period") or {}).get("from"), (ctx.get("period") or {}).get("to"))
    period = period if period[0] and period[1] else None

    m = _FIRST_Q.fullmatch(text)
    if m:
        which = "last" if (m[1] or m[2] or "") in ("last", "previous", "before", "earlier", "previously") else "first"
        return _result(operation="analyze", ask={"kind": "memory", "which": which})
    if _UNDO.fullmatch(text):
        return _result(operation="undo")
    if not screen:
        return None
    if _RESET.fullmatch(text):
        # "go back to the full Denver list": the extra word must belong to this search.
        known = " ".join([ctx["original_query"], (ctx["location"] or {}).get("requested", "")] + ctx["topic_queries"]).lower()
        extra = [w for w in re.findall(r"[a-z0-9]+", text) if w not in FILLER and w not in
                 set("start over again reset everything remove clear filter filters go back restore original initial full complete first search".split())]
        if all(w in known for w in extra):
            return _result(operation="reset")
        return None

    t = _Text(text)
    constraints, metrics = _take_conditions(t)
    if not constraints and not metrics:
        for operation, pattern in (("remove", _REMOVE), ("add", _ADD), ("keep_only", _KEEP)):
            m = pattern.fullmatch(text)
            if m:
                keys = _targets(m[1], screen, protected, names, period)
                if keys:
                    return _result(operation=operation, target_keys=keys, intent="compare")
                break

    found = _take_period(t)
    radius = _take_radius(t)
    view = _take_view(t)
    sort = _take_sort(t)
    count = None
    m = t.take(rf"(?:top|first) ({_NUMBER})")
    if m and not sort and re.search(r"\bby\b", t.rest):
        measure = _take_measure(t)
        sort = {"metric": measure, "direction": "desc"} if measure else None
    if m and (sort or constraints or metrics):
        count = _numbered(m[1])
    ask = None if sort else _take_question(t)
    if ask is None and re.search(r"\bhow much\b", t.rest):
        measure = _take_measure(t)
        ask = {"kind": "average", "measure": measure, "per_unit": True} if measure else None
    about = mentioned(query, screen)
    if ask is None and about and not (sort or radius or found or view or constraints or metrics):
        ask = _value_question(t)
    about = about if ask else None
    if about:
        import selection_service
        ask["property_key"] = str(about["PropertyBizKey"])
        for w in set(selection_service.tokens(about["PropertyName"])) | set(_plain(about["PropertyName"]).split()):
            t.take(re.escape(w))
    if found or view or ask:
        t.take(r"(?:total |operating )*(?:expenses?|costs?|opex|financials?|numbers|spend(?:ing)?)")
    if constraints or metrics:
        t.take(r"filter(?:ed)?(?: (?:them|by|to|for))*|keep|narrow(?: (?:them|it))?(?: down)?(?: to)?|limit(?: (?:them|it))?(?: to)?")
    if radius:
        t.take(r"how|try|expand|increase|widen|radius|nearby|around")
    if t.unexplained():
        return None
    if not (found or radius or view or sort or ask or constraints or metrics):
        return None

    result = _result(constraints=constraints, metric_constraints=metrics, sort=sort, nearby_count=count, ask=ask, data_view=view)
    if found:
        result["period"] = {"from": found[0], "to": found[1]}
    if metrics:
        result["metrics"] = ["units"]
    if radius:
        if not (ctx["reference_keys"] or ctx["reference_point"] or ctx["location"]):
            return None
        return {**result, "operation": "new", "intent": "nearest", "context_ref": "reference", "max_distance_miles": radius}
    changes = constraints or metrics or sort or count
    return {**result, "operation": "refine" if changes else "analyze", "intent": "list" if changes else "compare"}


def _quick_nearby(query: str) -> Optional[dict]:
    """"Compare <property> with nearby properties", "properties within 3 miles of <property>": understood without the
    model when the name is exactly one of our properties. Anything less certain goes to the model."""
    import ai_service
    import selection_service
    read = ai_service.fallback_intent(query)
    if not read or read["intent"] != "nearest" or len(read["property_names"]) != 1:
        return None
    wanted = selection_service.tokens(read["property_names"][0])
    hits = [k for k, n in property_service.name_lookup().items() if selection_service.tokens(n) == wanted]
    visible = property_service.visible_keys()
    if not any(k in visible for k in hits):
        return None
    read.pop("fallback", None)
    compares = re.match(r"\s*(?:please\s+)?(?:compare|benchmark|comp)\b", query, re.I)
    return {**read, "quick": True, "intent": "compare" if compares else "nearest", "include_nearby": bool(compares), "new_topic": True}


def quick_fresh(query: str) -> Optional[dict]:
    """A question that starts a new search and is completely clear on its own."""
    nearby = _quick_nearby(query)
    if nearby:
        return nearby
    t = _Text(_plain(query))
    ask = _take_question(t)
    if not ask or ask["kind"] != "groups" or t.unexplained():
        return None
    return {**_result(ask=ask, operation=None), "context_ref": "none", "new_topic": True}


_SAME = re.compile(r"\b(the same|do (?:this|that|it)|same (?:thing|search|filters?|for|in)|likewise|repeat (?:this|that|it))\b", re.I)


def enrich(parsed: dict, query: str, ctx: Optional[dict], screen: list) -> dict:
    """Completes the AI model's reading with what is plainly written in the question."""
    text = _plain(query)
    if not parsed.get("period"):
        found = parse_period(query)
        if found:
            parsed["period"] = {"from": found[0], "to": found[1]}
    if not parsed.get("data_view") and re.search(r"\bbudget|\bvariance", text):
        parsed["data_view"] = "both"
    if parsed.get("ask") is None and not parsed.get("sort"):
        parsed["ask"] = _take_question(_Text(text))
    if parsed.get("ask") is None and not parsed.get("sort") and not parsed.get("constraints"):
        if len(parsed.get("property_names") or []) == 1 or (screen and mentioned(query, screen)):
            parsed["ask"] = _value_question(_Text(text))
    ask = parsed.get("ask")
    if ask and "property_key" not in ask and screen:
        about = mentioned(query, screen)
        if about:
            ask["property_key"] = str(about["PropertyBizKey"])
    if ctx and parsed.get("max_distance_miles") is None and not parsed.get("property_names") and not parsed.get("location"):
        radius = _take_radius(_Text(text))
        if radius:
            parsed["max_distance_miles"] = radius
    if ctx and parsed.get("operation") in ("remove", "add", "keep_only") and not parsed.get("target_keys"):
        # The model may answer "the oldest property" as a name, or leave the names out.
        pattern = {"remove": _REMOVE, "add": _ADD, "keep_only": _KEEP}[parsed["operation"]]
        m = pattern.fullmatch(text)
        wanted = parsed.get("edit_names") or ([m[1]] if m else [])
        keys = []
        for name in wanted:
            for part in [name] if describe_target(name, screen, set(ctx["reference_keys"])) is not None else _split(name):
                hit = describe_target(part, screen, set(ctx["reference_keys"]))
                if hit:
                    keys += [k for k in hit if k not in keys]
        if keys and len(keys) >= len(wanted):
            parsed["target_keys"] = keys
    parsed["carry_over"] = bool(ctx and _SAME.search(query or "") and (parsed.get("location") or parsed.get("property_names")))
    return parsed


def spoken(constraints: list, metric_constraints: list) -> str:
    """Filters in words: "built after 2010, more than 200 units"."""
    words = {"gt": "more than", "gte": "at least", "lt": "fewer than", "lte": "at most", "eq": "exactly"}
    labels = {"occupancy_pct": "% occupancy", "units": "units", "avg_unit_sqft": "average square feet", "total_sqft": "total square feet",
              "occupied_units": "occupied units", "unit_days": "unit-days"}
    out = []
    for c in constraints or []:
        value, op = c.get("value"), c.get("op")
        shown = [f"{v:g}" if isinstance(v, (int, float)) else str(v) for v in (value if isinstance(value, list) else [value])]
        if c.get("field") == "YearBuilt":
            out.append({"gt": f"built after {shown[0]}", "gte": f"built in {shown[0]} or later", "lt": f"built before {shown[0]}",
                        "lte": f"built in {shown[0]} or earlier", "between": f"built {' to '.join(shown)}"}.get(op, f"built in {shown[0]}"))
        elif op == "same_as_subject":
            out.append(f"same {_field_words(c.get('field'))} as the reference")
        else:
            joined = " or ".join(shown)
            out.append(f"not {joined}" if op in ("ne", "not_in") else f"in {joined}" if c.get("field") in ("City", "State", "Market", "MSA") else joined)
    for c in metric_constraints or []:
        value, unit = c.get("value"), labels.get(c.get("metric"), str(c.get("metric")))
        shown = " to ".join(f"{v:g}" for v in value) if isinstance(value, list) else f"{value:g}"
        basis = {"percent_of_subject": "% of the reference property's", "percent_above_subject": "% above the reference property's",
                 "percent_below_subject": "% below the reference property's", "percentile": "th percentile of"}.get(c.get("basis"), "")
        out.append(f"{words.get(c.get('op'), '') + ' ' if c.get('op') != 'between' else ''}{shown}{basis} {unit}")
    return ", ".join(out)


def _field_words(field) -> str:
    label = next((label for key, label, _ in query_service.TABLE_COLUMNS if key == field), str(field))
    return label.lower()
