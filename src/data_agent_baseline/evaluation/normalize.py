from __future__ import annotations

import re
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

EMPTY_VALUES = {"", "na", "n/a", "nan", "nat", "none", "null", "<na>"}
DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")


def normalize_number(text: str) -> str | None:
    cleaned = text.replace(",", "").strip()
    if cleaned.startswith("+"):
        cleaned = cleaned[1:]
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    rounded = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if rounded == Decimal("-0.00"):
        rounded = Decimal("0.00")
    return f"{rounded:.2f}"


def normalize_date(text: str) -> str | None:
    match = DATE_RE.match(text.strip())
    if match is None:
        return None
    year, month, day = (int(part) for part in match.groups())
    try:
        date(year, month, day)
        return f"{year:04d}-{month:02d}-{day:02d}"
    except ValueError:
        return None


def normalize_datetime(text: str) -> str | None:
    candidate = text.strip()
    if "T" not in candidate and " " not in candidate:
        return None
    candidate = candidate.replace("Z", "+00:00")
    try:
        value = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value.isoformat(timespec="seconds") + "Z"
    return value.isoformat(timespec="seconds")


def normalize_cell(value: Any) -> str:
    text = "" if value is None else str(value).strip().replace("\r\n", "\n").replace("\r", "\n")
    if text.lower() in EMPTY_VALUES:
        return ""
    numeric = normalize_number(text)
    if numeric is not None:
        return numeric
    date = normalize_date(text)
    if date is not None:
        return date
    date_time = normalize_datetime(text)
    if date_time is not None:
        return date_time
    return text
