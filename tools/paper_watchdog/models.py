"""Shared data types and time helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


@dataclass
class Paper:
    id: str
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    published: str | None = None
    updated: str | None = None
    sources: list[str] = field(default_factory=list)
    urls: dict[str, str] = field(default_factory=dict)
    hf_upvotes: int = 0
    daily_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return ensure_utc(dt)


def format_dt(dt: datetime) -> str:
    return ensure_utc(dt).isoformat(timespec="seconds").replace("+00:00", "Z")


def make_run_id(now: datetime) -> str:
    return ensure_utc(now).strftime("%Y%m%dT%H%M%SZ")
