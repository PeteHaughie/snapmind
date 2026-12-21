"""Paper sources: arXiv API and Hugging Face Daily Papers.

All network access goes through a ``Fetcher`` callable so tests can inject
fake responses and never touch the network.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from .models import Paper, ensure_utc, format_dt, parse_dt

Fetcher = Callable[[str], str]

ARXIV_API_URL = "https://export.arxiv.org/api/query"
HF_DAILY_URL = "https://huggingface.co/api/daily_papers"
USER_AGENT = "snapmind-paper-watchdog/0.1 (research paper triage)"

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_VERSION_RE = re.compile(r"v\d+$")


class SourceError(RuntimeError):
    """Raised when a source cannot be fetched or parsed."""


def canonical_arxiv_id(raw: str | None) -> str | None:
    """Extract a versionless arXiv id from an id, URL, or arXiv: prefix."""
    if not raw:
        return None
    text = raw.strip()
    for marker in ("/abs/", "/pdf/", "/html/"):
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    text = text.split("?", 1)[0].split("#", 1)[0]
    if text.lower().endswith(".pdf"):
        text = text[:-4]
    text = text.strip("/")
    if text.lower().startswith("arxiv:"):
        text = text.split(":", 1)[1]
    text = _VERSION_RE.sub("", text)
    return text or None


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def http_get(url: str, *, timeout: float = 30, retries: int = 2, backoff: float = 2.0) -> str:
    """Fetch a URL as text with a small number of retries on transient failures."""
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code < 500 and exc.code != 429:
                break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        if attempt < retries:
            time.sleep(backoff * (2**attempt))
    raise SourceError(f"GET {url} failed: {last_error}") from last_error


def _coerce_paper_dict(item: dict[str, Any], source: str, *, now: datetime | None = None) -> Paper | None:
    """Normalise one source record. ``now`` is unused but kept for symmetry."""
    paper = item.get("paper") if isinstance(item.get("paper"), dict) else item
    if not isinstance(paper, dict):
        return None
    pid = canonical_arxiv_id(paper.get("id") or item.get("id"))
    if not pid:
        return None
    title = _clean(paper.get("title") or item.get("title"))
    abstract = _clean(paper.get("summary") or paper.get("abstract") or item.get("summary"))
    authors_raw = paper.get("authors") or []
    authors: list[str] = []
    for author in authors_raw:
        if isinstance(author, dict) and author.get("name"):
            authors.append(str(author["name"]))
        elif isinstance(author, str):
            authors.append(author)
    published = paper.get("publishedAt") or paper.get("published") or item.get("publishedAt")
    updated = paper.get("updatedAt") or paper.get("updated")
    daily_at = paper.get("submittedOnDailyAt") or item.get("submittedOnDailyAt")
    urls = {
        "arxiv_abs": f"https://arxiv.org/abs/{pid}",
        "arxiv_pdf": f"https://arxiv.org/pdf/{pid}",
    }
    if source == "hf_daily":
        urls["hf_paper"] = f"https://huggingface.co/papers/{pid}"
    upvotes = paper.get("upvotes") or 0
    try:
        upvotes_int = int(upvotes)
    except (TypeError, ValueError):
        upvotes_int = 0
    return Paper(
        id=pid,
        title=title,
        abstract=abstract,
        authors=authors,
        published=str(published) if published else None,
        updated=str(updated) if updated else None,
        sources=[source],
        urls=urls,
        hf_upvotes=upvotes_int if source == "hf_daily" else 0,
        daily_at=str(daily_at) if daily_at else None,
    )


def build_arxiv_query(arxiv_cfg: dict[str, Any]) -> str:
    categories = [f"cat:{cat}" for cat in arxiv_cfg.get("categories", [])]
    terms: list[str] = []
    for term in arxiv_cfg.get("search_terms", []):
        term = str(term).strip()
        if not term:
            continue
        escaped = term.replace('"', "")
        if " " in escaped or "-" in escaped:
            terms.append(f'abs:"{escaped}"')
        else:
            terms.append(f"abs:{escaped}")
    cat_query = " OR ".join(categories)
    if not terms:
        return f"({cat_query})" if cat_query else ""
    term_query = " OR ".join(terms)
    if cat_query:
        return f"({cat_query}) AND ({term_query})"
    return f"({term_query})"


def parse_arxiv_feed(xml_text: str) -> list[Paper]:
    """Parse an arXiv Atom feed into Paper records."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise SourceError(f"Invalid arXiv Atom feed: {exc}") from exc
    papers: list[Paper] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
        pid = canonical_arxiv_id(raw_id)
        if not pid:
            continue
        title = _clean(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
        abstract = _clean(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))
        authors = [
            _clean(author.findtext("atom:name", default="", namespaces=ATOM_NS))
            for author in entry.findall("atom:author", ATOM_NS)
        ]
        authors = [a for a in authors if a]
        published = entry.findtext("atom:published", default="", namespaces=ATOM_NS) or None
        updated = entry.findtext("atom:updated", default="", namespaces=ATOM_NS) or None
        urls = {
            "arxiv_abs": f"https://arxiv.org/abs/{pid}",
            "arxiv_pdf": f"https://arxiv.org/pdf/{pid}",
        }
        for link in entry.findall("atom:link", ATOM_NS):
            title_attr = link.attrib.get("title", "")
            href = link.attrib.get("href", "")
            if title_attr == "pdf" and href:
                urls["arxiv_pdf"] = href
            elif link.attrib.get("rel") == "alternate" and href:
                urls["arxiv_abs"] = href
        papers.append(
            Paper(
                id=pid,
                title=title,
                abstract=abstract,
                authors=authors,
                published=published,
                updated=updated,
                sources=["arxiv"],
                urls=urls,
                hf_upvotes=0,
            )
        )
    return papers


def _in_window(paper: Paper, window_start: datetime, *, date_field: str = "published") -> bool:
    published = parse_dt(paper.published if date_field == "published" else (paper.daily_at or paper.published))
    if published is None:
        return True
    return published >= window_start


def fetch_arxiv(
    cfg: dict[str, Any],
    *,
    window_start: datetime,
    now: datetime,
    fetcher: Fetcher | None = None,
) -> list[Paper]:
    arxiv_cfg = cfg.get("arxiv", {})
    query = build_arxiv_query(arxiv_cfg)
    if not query:
        return []
    params = {
        "search_query": query,
        "start": 0,
        "max_results": int(arxiv_cfg.get("max_results", 200)),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API_URL}?{urllib.parse.urlencode(params)}"
    http = cfg.get("http", {})
    getter = fetcher or (lambda u: http_get(u, timeout=http.get("timeout_seconds", 30), retries=http.get("retries", 2)))
    try:
        text = getter(url)
    except SourceError:
        raise
    except Exception as exc:  # pragma: no cover - defensive around injected fetchers
        raise SourceError(f"arXiv fetch failed: {exc}") from exc
    papers = parse_arxiv_feed(text)
    return [p for p in papers if _in_window(p, ensure_utc(window_start))]


def fetch_arxiv_by_id(
    cfg: dict[str, Any],
    paper_id: str,
    *,
    fetcher: Fetcher | None = None,
) -> Paper:
    """Fetch a single arXiv paper by id (manual backfill)."""
    params = {"id_list": paper_id, "max_results": 1}
    url = f"{ARXIV_API_URL}?{urllib.parse.urlencode(params)}"
    http = cfg.get("http", {})
    getter = fetcher or (lambda u: http_get(u, timeout=http.get("timeout_seconds", 30), retries=http.get("retries", 2)))
    try:
        text = getter(url)
    except SourceError:
        raise
    except Exception as exc:  # pragma: no cover - defensive around injected fetchers
        raise SourceError(f"arXiv id lookup failed: {exc}") from exc
    papers = parse_arxiv_feed(text)
    if not papers:
        raise SourceError(f"arXiv returned no paper for id {paper_id!r}")
    return papers[0]


def parse_hf_daily(payload: str | list[dict[str, Any]]) -> list[Paper]:
    """Parse Hugging Face Daily Papers JSON."""
    try:
        data = json.loads(payload) if isinstance(payload, str) else payload
    except json.JSONDecodeError as exc:
        raise SourceError(f"Invalid HF daily papers JSON: {exc}") from exc
    if not isinstance(data, list):
        raise SourceError("HF daily papers response must be a list")
    papers: list[Paper] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        paper = _coerce_paper_dict(item, "hf_daily")
        if paper is not None:
            papers.append(paper)
    return papers


def fetch_hf_daily(
    cfg: dict[str, Any],
    *,
    window_start: datetime,
    now: datetime,
    fetcher: Fetcher | None = None,
) -> list[Paper]:
    hf_cfg = cfg.get("hf_daily", {})
    limit = int(hf_cfg.get("limit", 100))
    url = f"{HF_DAILY_URL}?{urllib.parse.urlencode({'limit': limit})}"
    http = cfg.get("http", {})
    getter = fetcher or (lambda u: http_get(u, timeout=http.get("timeout_seconds", 30), retries=http.get("retries", 2)))
    try:
        text = getter(url)
    except SourceError:
        raise
    except Exception as exc:  # pragma: no cover - defensive around injected fetchers
        raise SourceError(f"HF daily fetch failed: {exc}") from exc
    papers = parse_hf_daily(text)
    # HF's daily list is curated by "submitted on daily" date, which can be
    # several days after the paper's arXiv date. Use that for the window.
    return [p for p in papers if _in_window(p, ensure_utc(window_start), date_field="daily_at")]


def merge_papers(existing: Paper, incoming: Paper) -> Paper:
    """Merge metadata for the same canonical id from another source or poll."""
    sources = list(dict.fromkeys([*existing.sources, *incoming.sources]))
    urls = dict(incoming.urls)
    urls.update(existing.urls)
    # Prefer arXiv/API metadata when present, fall back to incoming.
    title = existing.title if existing.title and existing.title != "Untitled" else incoming.title
    abstract = existing.abstract if len(existing.abstract) >= len(incoming.abstract) else incoming.abstract
    authors = existing.authors or incoming.authors
    published = existing.published or incoming.published
    updated = incoming.updated or existing.updated
    return Paper(
        id=existing.id,
        title=title,
        abstract=abstract,
        authors=authors,
        published=published,
        updated=updated,
        sources=sources,
        urls=urls,
        hf_upvotes=max(existing.hf_upvotes, incoming.hf_upvotes),
        daily_at=incoming.daily_at or existing.daily_at,
    )


def window_start_for(
    last_poll: datetime | None,
    now: datetime,
    *,
    lookback_days: int,
    overlap_hours: int,
) -> datetime:
    now = ensure_utc(now)
    if last_poll is None:
        return now - timedelta(days=lookback_days)
    return ensure_utc(last_poll) - timedelta(hours=overlap_hours)


__all__ = [
    "ARXIV_API_URL",
    "HF_DAILY_URL",
    "Fetcher",
    "SourceError",
    "build_arxiv_query",
    "canonical_arxiv_id",
    "fetch_arxiv",
    "fetch_arxiv_by_id",
    "fetch_hf_daily",
    "format_dt",
    "http_get",
    "merge_papers",
    "parse_arxiv_feed",
    "parse_hf_daily",
    "window_start_for",
]
