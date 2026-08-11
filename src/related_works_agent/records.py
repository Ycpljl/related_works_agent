"""Shared record utilities."""

from __future__ import annotations

import math


def is_missing(value: object) -> bool:
    if value is None:
        return True

    if isinstance(value, float) and math.isnan(value):
        return True

    text = str(value).strip()
    return text == "" or text.upper() == "N/A" or text.lower() == "nan"


def fill_missing(record: dict, updates: dict) -> dict:
    """Return a copy with missing values filled from updates."""
    merged = dict(record)
    for key, value in updates.items():
        if not is_missing(value) and is_missing(merged.get(key)):
            merged[key] = value
    return merged


def ensure_fields(record: dict, fields: list[str], missing_value: str = "N/A") -> dict:
    ensured = dict(record)
    for field in fields:
        if is_missing(ensured.get(field)):
            ensured[field] = missing_value
    return ensured
