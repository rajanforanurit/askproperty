"""'Mail this data': emails an Excel file built by the visual to the signed-in Power BI user.

The file is passed to an Azure Logic App (MAIL_FLOW_URI) that sends it through Office 365 Outlook. Before that,
this module checks the recipient against MAIL_ALLOWED_DOMAINS, the file size and type, and a per-user hourly
limit, so the endpoint cannot be used to send data anywhere else or to flood a mailbox.
"""
import base64
import binascii
import collections
import html
import logging
import re
import threading
import time
from datetime import datetime, timezone
from typing import Optional

import requests

from config import settings

logger = logging.getLogger(__name__)

_EMAIL = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}$")
_FILE_NAME = re.compile(r"[^A-Za-z0-9 ._()-]+")
_sent: dict = collections.defaultdict(collections.deque)
_sent_lock = threading.Lock()


class MailError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def configured() -> bool:
    return bool(settings.MAIL_FLOW_URI)


def check_recipient(address: Optional[str]) -> str:
    to = (address or "").strip()
    if not _EMAIL.match(to) or len(to) > 254:
        raise MailError(400, "invalid_recipient",
                        "Your Power BI sign-in isn't an email address, so the data can't be mailed. "
                        "Ask the report owner to add the User Email field (USERPRINCIPALNAME()).")
    domain = to.rsplit("@", 1)[1].lower()
    allowed = settings.MAIL_ALLOWED_DOMAINS
    if not allowed:
        raise MailError(503, "mail_not_configured",
                        "Mailing data isn't set up yet: no allowed email domains are configured.")
    if not any(domain == d or domain.endswith("." + d) for d in allowed):
        raise MailError(403, "recipient_not_allowed",
                        f"Data can only be mailed to company addresses ({', '.join(allowed)}).")
    return to


def _check_file(file_base64: str) -> int:
    try:
        raw = base64.b64decode(file_base64 or "", validate=True)
    except (binascii.Error, ValueError):
        raise MailError(400, "invalid_request", "The attachment could not be read.")
    if not raw.startswith(b"PK"):  # every .xlsx file is a zip archive
        raise MailError(400, "invalid_request", "The attachment is not an Excel file.")
    limit = int(settings.MAIL_MAX_ATTACHMENT_MB * 1024 * 1024)
    if len(raw) > limit:
        raise MailError(413, "too_large", f"The file is larger than {settings.MAIL_MAX_ATTACHMENT_MB:g} MB.")
    return len(raw)


def _check_rate(to: str) -> None:
    limit = settings.MAIL_RATE_LIMIT_PER_HOUR
    if limit <= 0:
        return
    now = time.time()
    with _sent_lock:
        times = _sent[to.lower()]
        while times and now - times[0] > 3600:
            times.popleft()
        if len(times) >= limit:
            wait = int(3600 - (now - times[0])) // 60 + 1
            raise MailError(429, "rate_limited",
                            f"You've mailed {limit} files in the last hour. Try again in about {wait} minutes.")
        times.append(now)


def _file_name(name: Optional[str]) -> str:
    base = _FILE_NAME.sub(" ", (name or "").strip()).strip() or "Ask Highmark data"
    base = re.sub(r"\.xlsx$", "", base, flags=re.I)[:120].strip()
    return f"{base}.xlsx"


def _body(title: str, details: dict) -> str:
    rows = []
    for label, value in details.items():
        if value in (None, "", [], {}):
            continue
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(v) for v in value)
        rows.append(
            f"<tr><td style=\"padding:4px 14px 4px 0;color:#64748b;white-space:nowrap;vertical-align:top\">"
            f"{html.escape(str(label))}</td><td style=\"padding:4px 0\">{html.escape(str(value))}</td></tr>"
        )
    table = f"<table style=\"border-collapse:collapse;font-size:14px\">{''.join(rows)}</table>" if rows else ""
    return (
        "<div style=\"font-family:Segoe UI,Arial,sans-serif;font-size:14px;color:#0b1220\">"
        f"<p>Hello,</p><p>Here is the data you requested from <b>Ask Highmark</b>: {html.escape(title)}. "
        "The Excel file is attached.</p>"
        f"{table}"
        "<p style=\"color:#64748b;font-size:12px;margin-top:18px\">Sent from the Ask Highmark Power BI visual "
        "because you clicked “Mail this data”. The file contains only data you can see in the report.</p></div>"
    )


def send_export(to: str, file_name: str, file_base64: str, title: str, details: dict) -> dict:
    if not configured():
        raise MailError(503, "mail_not_configured", "Mailing data isn't set up yet (MAIL_FLOW_URI is missing).")
    recipient = check_recipient(to)
    size = _check_file(file_base64)
    _check_rate(recipient)
    name = _file_name(file_name)
    clean_title = (title or "Comp data").strip()[:150]
    subject = f"Ask Highmark – {clean_title} – {datetime.now().strftime('%d %b %Y')}"
    payload = {
        "to": recipient,
        "subject": subject,
        "body_html": _body(clean_title, details or {}),
        "file_name": name,
        "file_base64": file_base64,
    }
    started = time.perf_counter()
    try:
        response = requests.post(settings.MAIL_FLOW_URI, json=payload, timeout=settings.MAIL_TIMEOUT_SECONDS)
    except requests.RequestException as e:
        _undo_rate(recipient)
        logger.error("Mail export: Logic App unreachable: %s", type(e).__name__)
        raise MailError(502, "mail_failed", "The email service couldn't be reached. Please try again.")
    ms = round((time.perf_counter() - started) * 1000)
    if not 200 <= response.status_code < 300:
        _undo_rate(recipient)
        logger.error("Mail export failed: HTTP %s from the Logic App: %s", response.status_code, response.text[:400])
        raise MailError(502, "mail_failed", "The email couldn't be sent. Please try again in a moment.")
    # Audit trail: who received which file and when (never the data itself).
    logger.info("Mail export sent: to=%s file=%s bytes=%d sheets=%s ms=%d",
                recipient, name, size, details.get("Sheets"), ms)
    return {"sent": True, "to": recipient, "file_name": name,
            "sent_at": datetime.now(timezone.utc).isoformat()}


def _undo_rate(to: str) -> None:
    # A failed send does not count towards the hourly limit.
    with _sent_lock:
        times = _sent.get(to.lower())
        if times:
            times.pop()
