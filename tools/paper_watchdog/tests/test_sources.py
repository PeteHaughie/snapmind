from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tools.paper_watchdog.sources import (
    SourceError,
    build_arxiv_query,
    canonical_arxiv_id,
    fetch_arxiv,
    fetch_arxiv_by_id,
    fetch_hf_daily,
    merge_papers,
    parse_arxiv_feed,
    parse_hf_daily,
)
from tools.paper_watchdog.tests.helpers import arxiv_xml, base_config, hf_json

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://arxiv.org/abs/2612.31328v1", "2612.31328"),
        ("https://arxiv.org/pdf/2405.04434v2.pdf", "2405.04434"),
        ("arXiv:2405.04434v3", "2405.04434"),
        ("2405.04434", "2405.04434"),
        ("http://arxiv.org/abs/hep-th/9901001v1", "hep-th/9901001"),
        ("https://arxiv.org/abs/2612.31328#section", "2612.31328"),
        (None, None),
        ("", None),
    ],
)
def test_canonical_arxiv_id(raw, expected):
    assert canonical_arxiv_id(raw) == expected


def test_parse_arxiv_feed_normalizes_and_extracts_links():
    xml = arxiv_xml(
        [
            {
                "id": "2612.00001v2",
                "title": "  A   New\n Attention ",
                "summary": " Line one.\n Line two. ",
                "published": "2026-12-20T10:00:00Z",
                "authors": ["Ada Lovelace", "Alan Turing"],
            }
        ]
    )
    papers = parse_arxiv_feed(xml)
    assert len(papers) == 1
    p = papers[0]
    assert p.id == "2612.00001"
    assert p.title == "A New Attention"
    assert p.abstract == "Line one. Line two."
    assert p.authors == ["Ada Lovelace", "Alan Turing"]
    assert p.sources == ["arxiv"]
    assert p.urls["arxiv_abs"] == "https://arxiv.org/abs/2612.00001"
    assert p.urls["arxiv_pdf"] == "https://arxiv.org/pdf/2612.00001"


def test_parse_arxiv_feed_rejects_garbage():
    with pytest.raises(SourceError):
        parse_arxiv_feed("<not xml")


def test_parse_hf_daily_nested_paper():
    payload = hf_json(
        [
            {
                "id": "2612.00002",
                "title": "HF Attention",
                "summary": "Interesting attention work.",
                "published": "2026-12-20T00:00:00.000Z",
                "upvotes": 42,
                "authors": ["Grace Hopper"],
            }
        ]
    )
    papers = parse_hf_daily(payload)
    assert len(papers) == 1
    p = papers[0]
    assert p.id == "2612.00002"
    assert p.title == "HF Attention"
    assert p.sources == ["hf_daily"]
    assert p.hf_upvotes == 42
    assert p.authors == ["Grace Hopper"]
    assert p.urls["hf_paper"] == "https://huggingface.co/papers/2612.00002"


def test_parse_hf_daily_rejects_non_list():
    with pytest.raises(SourceError):
        parse_hf_daily(json.dumps({"error": "nope"}))


def test_merge_papers_unions_sources_and_keeps_upvotes():
    arxiv_p = parse_arxiv_feed(arxiv_xml([{"id": "2612.00003", "title": "T", "summary": "short"}]))[0]
    hf_p = parse_hf_daily(
        hf_json([{"id": "2612.00003", "title": "T", "summary": "a much longer abstract", "upvotes": 9}])
    )[0]
    merged = merge_papers(arxiv_p, hf_p)
    assert merged.sources == ["arxiv", "hf_daily"]
    assert merged.abstract == "a much longer abstract"
    assert merged.hf_upvotes == 9
    assert "hf_paper" in merged.urls


def test_fetch_arxiv_builds_query_and_filters_window():
    seen_urls: list[str] = []

    def fetcher(url: str) -> str:
        seen_urls.append(url)
        return arxiv_xml(
            [
                {"id": "2612.00010", "published": "2026-12-21T09:00:00Z", "summary": "attention"},
                {"id": "2612.00011", "published": "2026-11-01T09:00:00Z", "summary": "attention"},
            ]
        )

    cfg = base_config(
        Path("."),
        arxiv={
            "categories": ["cs.CL", "cs.LG"],
            "search_terms": ["KV cache", "attention"],
            "max_results": 25,
        },
    )
    papers = fetch_arxiv(cfg, window_start=datetime(2026, 12, 20, tzinfo=timezone.utc), now=NOW, fetcher=fetcher)
    assert [p.id for p in papers] == ["2612.00010"]
    assert "search_query=" in seen_urls[0]
    assert "max_results=25" in seen_urls[0]
    query = build_arxiv_query(cfg["arxiv"])
    assert "cat:cs.CL" in query and "cat:cs.LG" in query
    assert 'abs:"KV cache"' in query and "abs:attention" in query


def test_fetch_hf_filters_window():
    cfg = base_config(Path("."))
    payload = hf_json(
        [
            {
                "id": "2612.00020",
                "published": "2026-12-21T00:00:00.000Z",
                "daily": "2026-12-21T00:00:00.000Z",
                "summary": "attention",
            },
            {
                "id": "2612.00021",
                "published": "2026-10-01T00:00:00.000Z",
                "daily": "2026-10-01T00:00:00.000Z",
                "summary": "attention",
            },
            # Old arXiv paper newly featured in Daily Papers: included by daily date.
            {
                "id": "2612.00022",
                "published": "2026-11-20T00:00:00.000Z",
                "daily": "2026-12-20T00:00:00.000Z",
                "summary": "attention",
            },
        ]
    )
    papers = fetch_hf_daily(
        cfg, window_start=datetime(2026, 12, 20, tzinfo=timezone.utc), now=NOW, fetcher=lambda url: payload
    )
    assert [p.id for p in papers] == ["2612.00020", "2612.00022"]


def test_fetch_arxiv_by_id_returns_paper_or_errors():
    cfg = base_config(Path("."))
    xml = arxiv_xml([{"id": "2405.04434", "title": "DeepSeek"}])
    paper = fetch_arxiv_by_id(cfg, "2405.04434", fetcher=lambda url: xml)
    assert paper.id == "2405.04434"
    with pytest.raises(SourceError):
        fetch_arxiv_by_id(cfg, "2405.04434", fetcher=lambda url: arxiv_xml([]))
