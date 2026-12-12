"""Live NSE News Headline Fetcher (Used ONLY in Live Mode, never in backtests)."""

from __future__ import annotations

import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import yfinance as yf


def fetch_live_headlines(symbol: str, max_items: int = 5) -> list[dict[str, str]]:
    """Fetch recent headlines via Google News RSS with yfinance fallback; never raises."""
    clean_sym = symbol.replace(".NS", "").strip()
    if not clean_sym:
        return []

    query = urllib.parse.quote_plus(f"{clean_sym} NSE stock")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        items: list[dict[str, str]] = []
        for item in root.findall("./channel/item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                items.append({"title": title, "published": pub})
        if items:
            return items
    except Exception:
        pass

    try:
        raw_news = yf.Ticker(symbol).news or []
        fallback_items: list[dict[str, str]] = []
        for entry in raw_news[:max_items]:
            if not isinstance(entry, dict):
                continue
            content = entry.get("content") if isinstance(entry.get("content"), dict) else {}
            title = str(entry.get("title") or content.get("title") or "").strip()
            pub = str(
                entry.get("providerPublishTime") or content.get("pubDate") or ""
            ).strip()
            if title:
                fallback_items.append({"title": title, "published": pub})
        return fallback_items
    except Exception:
        return []
