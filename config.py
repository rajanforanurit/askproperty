import os
from dotenv import load_dotenv
load_dotenv()
def _parse_int_list(value: str) -> list:
    result = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            result.append(int(part))
        except ValueError:
            continue
    return result


class Settings:
    DB_SERVER: str = os.getenv("DB_SERVER", "")
    DB_NAME: str = os.getenv("DB_NAME", "")
    DB_USERNAME: str = os.getenv("DB_USERNAME", "")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    DB_DRIVER: str = os.getenv("DB_DRIVER", "pymssql")

    PRODUCT_TABLE: str = os.getenv("REBA_PRODUCT_TABLE", "Reba_Product")
    UNITS_COLUMN: str = os.getenv("UNITS_COLUMN", "NumberOfUnits")

    FACTUNIT_TABLE: str = os.getenv("REBA_FACTUNIT_TABLE", "Reba_FactUnit")
    FACTUNIT_PROPERTY_COLUMN: str = os.getenv("FACTUNIT_PROPERTY_COLUMN", "Property BizKey")
    FACTUNIT_UNIT_COLUMN: str = os.getenv("FACTUNIT_UNIT_COLUMN", "Unit BizKey")
    FACTUNIT_MONTH_COLUMN: str = os.getenv("FACTUNIT_MONTH_COLUMN", "YearMonthKey")
    FACTUNIT_DAYS_COLUMN: str = os.getenv("FACTUNIT_DAYS_COLUMN", "DaysCount")
    FACTUNIT_OCCUPIED_COLUMN: str = os.getenv("FACTUNIT_OCCUPIED_COLUMN", "OccupiedUnitCount")
    FACTUNIT_AREA_COLUMN: str = os.getenv("FACTUNIT_AREA_COLUMN", "UnitSquare")
    UNIT_DUPLICATE_MODE: str = os.getenv("UNIT_DUPLICATE_MODE", "max").strip().lower()
    UNIT_DEFAULT_PERIOD_MONTHS: int = int(os.getenv("UNIT_DEFAULT_PERIOD_MONTHS", "1"))
    CHART_MAX_BARS: int = int(os.getenv("CHART_MAX_BARS", "50"))
    CHART_MAX_SLICES: int = int(os.getenv("CHART_MAX_SLICES", "12"))

    FACTGL_TABLE: str = os.getenv("REBA_FACTGL_TABLE", "Reba_FactGL")
    BUDGET_TABLE: str = os.getenv("REBA_BUDGET_TABLE", "Reba_Budget")
    GL_ACCOUNT_TABLE: str = os.getenv("REBA_GL_ACCOUNT_TABLE", "Reba_GeneralLedgerAccount")
    GL_BOOK_TABLE: str = os.getenv("REBA_GL_BOOK_TABLE", "Reba_GeneralLedgerBook")

    FIN_PROPERTY_KEY_COLUMN: str = os.getenv("FIN_PROPERTY_KEY_COLUMN", "Property BizKey")
    ACTUAL_VALUE_COLUMN: str = os.getenv("ACTUAL_VALUE_COLUMN", "Dollar")
    BUDGET_VALUE_COLUMN: str = os.getenv("BUDGET_VALUE_COLUMN", "Budget")

    ACTUAL_BOOK_KEYS: list = _parse_int_list(os.getenv("ACTUAL_BOOK_KEYS", ""))
    BUDGET_BOOK_KEYS: list = _parse_int_list(os.getenv("BUDGET_BOOK_KEYS", ""))

    GL_ACCOUNT_KEY_COLUMN: str = os.getenv("GL_ACCOUNT_KEY_COLUMN", "GLAccountKey")
    GL_ACCOUNT_NAME_COLUMN: str = os.getenv("GL_ACCOUNT_NAME_COLUMN", "")
    GL_ACCOUNT_CATEGORY_COLUMN: str = os.getenv("GL_ACCOUNT_CATEGORY_COLUMN", "")
    GL_ACCOUNT_CODE_COLUMN: str = os.getenv("GL_ACCOUNT_CODE_COLUMN", "")
    GL_ACCOUNT_LEVEL2_COLUMN: str = os.getenv("GL_ACCOUNT_LEVEL2_COLUMN", "GL Account Level 2")
    GL_ACCOUNT_LEVEL3_COLUMN: str = os.getenv("GL_ACCOUNT_LEVEL3_COLUMN", "GL Account Level 3")

    # GL stores expenses as negative dollars; -1 shows them as positive like the operating expense report.
    OPEX_SIGN_MULTIPLIER: float = float(os.getenv("OPEX_SIGN_MULTIPLIER", "-1"))
    # Optional: only accept expense accounts whose hierarchy path contains this text (e.g. "OPERATING EXPENSE").
    OPEX_ROOT_FILTER: str = os.getenv("OPEX_ROOT_FILTER", "").strip()

    # Expense report period when none is asked for: the trailing N completed accounting periods (12 = T12).
    # 0 = the old default (year to date).
    FIN_DEFAULT_PERIOD_MONTHS: int = int(os.getenv("FIN_DEFAULT_PERIOD_MONTHS", "12"))
    # Months at the end of the calendar that are still open: 1 = the current month is never treated as closed.
    FIN_CLOSE_LAG_MONTHS: int = int(os.getenv("FIN_CLOSE_LAG_MONTHS", "1"))
    # Optional YYYYMM pin for the last closed accounting month (overrides the lag rule), e.g. 202609.
    FIN_LAST_CLOSED_MONTH: str = os.getenv("FIN_LAST_CLOSED_MONTH", "").strip()

    CACHE_TTL_SECONDS: int = int(os.getenv("CACHE_TTL_SECONDS", "900"))
    FINANCIAL_CACHE_TTL_SECONDS: int = int(os.getenv("FINANCIAL_CACHE_TTL_SECONDS", "900"))
    FINANCIAL_CACHE_MAX_ENTRIES: int = int(os.getenv("FINANCIAL_CACHE_MAX_ENTRIES", "6000"))

    ACTIVE_STATUSES: list = os.getenv("ACTIVE_STATUSES", "Active,Stabilizing,Lease-Up").split(",")

    # Comps are residential only. Properties whose AssetType looks non-residential are dropped when the property
    # table is loaded, so they never appear in searches, nearby lists, area results or comparisons.
    RESIDENTIAL_ONLY: bool = os.getenv("RESIDENTIAL_ONLY", "true").strip().lower() in ("1", "true", "yes", "on")
    # Optional allow-list of AssetType values (comma separated, case-insensitive). When set, ONLY these are kept.
    RESIDENTIAL_ASSET_TYPES: list = [
        v.strip().lower() for v in os.getenv("RESIDENTIAL_ASSET_TYPES", "").split(",") if v.strip()
    ]
    # Words that mark an AssetType as non-residential (whole-word match), used when no allow-list is set.
    NON_RESIDENTIAL_ASSET_KEYWORDS: list = [
        v.strip().lower() for v in os.getenv(
            "NON_RESIDENTIAL_ASSET_KEYWORDS",
            "retail,office,commercial,industrial,warehouse,land,hotel,hospitality,parking,storage,self storage,"
            "medical,flex,data center,restaurant,shopping,mall,manufacturing,lab,laboratory",
        ).split(",") if v.strip()
    ]

    DEFAULT_NEARBY_COUNT: int = int(os.getenv("DEFAULT_NEARBY_COUNT", "5"))
    MAX_NEARBY_COUNT: int = int(os.getenv("MAX_NEARBY_COUNT", "20"))
    RADIUS_RESULT_CAP: int = int(os.getenv("RADIUS_RESULT_CAP", "50"))
    DEFAULT_SELECTED_COUNT: int = int(os.getenv("DEFAULT_SELECTED_COUNT", "6"))
    # Lists and place searches tick every match, up to this many (the expense report is loaded for the ticked ones).
    LIST_SELECTED_COUNT: int = int(os.getenv("LIST_SELECTED_COUNT", "25"))
    # Profit Center Category shown when the visual does not say which ones its Filter shows (comma separated).
    # Must match the visual's own default, so counts, "the first three" and the screen always agree. "*" = all.
    DEFAULT_PROFIT_CENTERS: list = [
        v.strip() for v in os.getenv("DEFAULT_PROFIT_CENTERS", "Residential").split(",") if v.strip()
    ]
    # Optional column of the property table with the real "Average $ /unit" figure. Empty = the column is not shown.
    AVG_PER_UNIT_COLUMN: str = os.getenv("AVG_PER_UNIT_COLUMN", "").strip().strip("[]")
    # Clear follow-ups ("undo that", "sort by units", "remove the second one") are understood without the AI model.
    QUICK_FOLLOW_UPS: bool = os.getenv("QUICK_FOLLOW_UPS", "true").strip().lower() in ("1", "true", "yes", "on")
    DEFAULT_REFERENCE_RADIUS_MILES: float = float(os.getenv("DEFAULT_REFERENCE_RADIUS_MILES", "10"))

    GEOCODE_PROVIDER: str = os.getenv("GEOCODE_PROVIDER", "").strip().lower()
    GEOCODE_URL: str = os.getenv("GEOCODE_URL", "")
    GEOCODE_API_KEY: str = os.getenv("GEOCODE_API_KEY", "")
    GEOCODE_TIMEOUT_SECONDS: int = int(os.getenv("GEOCODE_TIMEOUT_SECONDS", "8"))
    LOCATION_FALLBACK_RADII_MILES: list = [
        float(v) for v in os.getenv("LOCATION_FALLBACK_RADII_MILES", "25,50,100").split(",") if v.strip()
    ]
    LOCATION_PROXIMITY_RADII_MILES: list = [
        float(v) for v in os.getenv("LOCATION_PROXIMITY_RADII_MILES", "5,10,25,50,100").split(",") if v.strip()
    ]
    LOCATION_MAX_GEOCODE_MISSING: int = int(os.getenv("LOCATION_MAX_GEOCODE_MISSING", "10"))

    ASK_AI_ENDPOINT: str = os.getenv("ASK_AI_ENDPOINT", "")
    ASK_AI_API_KEY: str = os.getenv("ASK_AI_API_KEY", "")
    ASK_AI_MODEL_NAME: str = os.getenv("ASK_AI_MODEL_NAME", "")
    # Longest wait for the model's answer. Kept well under the visual's 60 second limit, so a slow model falls
    # back to the rule-based reader (or a clear error) instead of the request timing out in the visual.
    ASK_AI_TIMEOUT_SECONDS: int = min(45, int(os.getenv("ASK_AI_TIMEOUT_SECONDS", "25")))
    ASK_AI_MAX_TOKENS: int = int(os.getenv("ASK_AI_MAX_TOKENS", "1500"))
    # Optional JSON merged into the model request, e.g. {"reasoning_effort":"low"} or
    # {"response_format":{"type":"json_object"}}. Empty = send nothing extra (previous behaviour).
    ASK_AI_EXTRA_PARAMS: str = os.getenv("ASK_AI_EXTRA_PARAMS", "").strip()
    # How the model is asked for structured output: "prompt" (JSON described in the prompt, validated by the
    # backend; works with any model), "json_object" (response_format) or "tools" (forced function call).
    # When the model is unreachable, answer common comp questions with a small rule-based reader instead of failing.
    ASK_AI_FALLBACK: bool = os.getenv("ASK_AI_FALLBACK", "true").strip().lower() in ("1", "true", "yes", "on")
    ASK_AI_OUTPUT_MODE: str = os.getenv("ASK_AI_OUTPUT_MODE", "prompt").strip().lower()
    # Seconds an identical question (same conversation context) reuses the parsed intent. 0 disables.
    INTENT_CACHE_TTL_SECONDS: int = int(os.getenv("INTENT_CACHE_TTL_SECONDS", "600"))
    INTENT_CACHE_MAX_ENTRIES: int = int(os.getenv("INTENT_CACHE_MAX_ENTRIES", "256"))

    SECRET_KEY: str = os.getenv("SECRET_KEY", "")

    # MongoDB: where every question and answer (collection "interactions") and every saved response
    # (collection "saved_responses") and conversation (collection "conversations") is stored. MONGODB_DB is only needed when the connection string names none.
    # A MongoDB connection string that was put in SAVECHAT_URI is used too: that setting is for a web address.
    _SAVECHAT: str = os.getenv("SAVECHAT_URI", "").strip()
    _SAVECHAT_IS_MONGO: bool = _SAVECHAT.lower().startswith(("mongodb://", "mongodb+srv://"))
    MONGODB_URI: str = os.getenv("MONGODB_URI", "").strip() or (_SAVECHAT if _SAVECHAT_IS_MONGO else "")
    MONGODB_DB: str = os.getenv("MONGODB_DB", "").strip()
    # Records waiting for MongoDB to come back. Empty = /home/data/askhighmark/mongo-spool on Azure App Service.
    MONGO_SPOOL_DIR: str = os.getenv("MONGO_SPOOL_DIR", "").strip()
    # Responses up to this size are stored as readable documents, larger ones gzip-compressed (still complete).
    INTERACTION_INLINE_MAX_KB: int = int(os.getenv("INTERACTION_INLINE_MAX_KB", "1500"))
    # Delete interactions after this many days. 0 = keep them.
    INTERACTION_RETENTION_DAYS: int = int(os.getenv("INTERACTION_RETENTION_DAYS", "0"))

    # Optional web address (http/https) that also receives a copy of every saved response.
    SAVECHAT_URI: str = "" if _SAVECHAT_IS_MONGO else _SAVECHAT
    # "Mail this data": Logic App that sends the email (its HTTP trigger URL, kept secret), the company email
    # domains allowed to receive data (comma separated, e.g. "highmark.com,anuritinnovation.com"), the largest
    # attachment, and how many files one person may mail per hour.
    MAIL_FLOW_URI: str = os.getenv("MAIL_FLOW_URI", "").strip()
    MAIL_ALLOWED_DOMAINS: list = [
        d.strip().lower().lstrip("@") for d in os.getenv("MAIL_ALLOWED_DOMAINS", "").split(",") if d.strip()
    ]
    MAIL_MAX_ATTACHMENT_MB: float = float(os.getenv("MAIL_MAX_ATTACHMENT_MB", "5"))
    MAIL_RATE_LIMIT_PER_HOUR: int = int(os.getenv("MAIL_RATE_LIMIT_PER_HOUR", "10"))
    MAIL_TIMEOUT_SECONDS: int = int(os.getenv("MAIL_TIMEOUT_SECONDS", "45"))

    # Conversation history is stored in MongoDB. This folder is where earlier versions kept it (imported from here),
    # and where it is kept only while MONGODB_URI is not set. Empty = /home/data/askhighmark/history on Azure App
    # Service, ./data/history elsewhere. HISTORY_MAX_CONVERSATIONS: how many the History tab lists per user.
    HISTORY_DIR: str = os.getenv("HISTORY_DIR", "").strip()
    HISTORY_MAX_CONVERSATIONS: int = int(os.getenv("HISTORY_MAX_CONVERSATIONS", "50"))
    HISTORY_MAX_BYTES: int = int(os.getenv("HISTORY_MAX_BYTES", str(4 * 1024 * 1024)))
    SAVECHAT_TIMEOUT_SECONDS: int = int(os.getenv("SAVECHAT_TIMEOUT_SECONDS", "30"))


settings = Settings()


def validate_settings():
    missing = [
        name for name in ["DB_SERVER", "DB_NAME", "DB_USERNAME", "DB_PASSWORD"]
        if not getattr(settings, name)
    ]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")


def validate_ask_ai_settings():
    missing = [
        name for name in ["ASK_AI_ENDPOINT", "ASK_AI_API_KEY", "ASK_AI_MODEL_NAME"]
        if not getattr(settings, name)
    ]
    if missing:
        raise RuntimeError(f"Missing required Ask AI environment variables: {', '.join(missing)}")


def validate_secret_key_settings():
    if not settings.SECRET_KEY:
        raise RuntimeError("Missing required environment variable: SECRET_KEY")


def validate_savechat_settings():
    if not settings.SAVECHAT_URI:
        raise RuntimeError("Missing required environment variable: SAVECHAT_URI")
