"""Brave Search API による Web 検索と、参照 URL のページ取得。

Gemini の google_search / url_context グラウンディングの代替。
検索結果は web_hits 形式（{title, url, snippet}）で返し、
法令名推定プロンプトおよびレポートの参考情報として使用する。
"""

import html
import logging
import re

import requests
from url_validator import safe_get

logger = logging.getLogger(__name__)

BRAVE_SEARCH_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

# ページ本文をプロンプトに含める際の最大文字数
PAGE_TEXT_MAX_CHARS = 4000


def brave_search(query: str, api_key: str, count: int = 8) -> list[dict]:
    """Brave Search API で Web 検索し、web_hits 形式のリストを返す。

    API キーが未設定の場合は Web 検索をスキップして空リストを返す。
    """
    if not api_key:
        logger.info("BRAVE_API_KEY is not set. Skipping web search.")
        return []
    try:
        resp = requests.get(
            BRAVE_SEARCH_ENDPOINT,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": api_key,
            },
            params={
                "q": query,
                "count": count,
                "country": "jp",
                "search_lang": "ja",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error(f"Brave search failed: {e}")
        return []

    results = (data.get("web") or {}).get("results") or []
    web_hits = []
    for r in results:
        url = r.get("url")
        if not url:
            continue
        web_hits.append(
            {
                "title": _strip_tags(r.get("title", "")) or url,
                "url": url,
                "snippet": _strip_tags(r.get("description", "")),
            }
        )
    logger.info(f"Brave search returned {len(web_hits)} results for query: {query[:80]}")
    return web_hits


def _strip_tags(text: str) -> str:
    """Brave のハイライトタグ等の HTML タグを除去してプレーンテキスト化する。"""
    if not text:
        return ""
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def _extract_page_text(body: str) -> str:
    """HTML からタイトル以外の本文テキストを抽出する（簡易版）。"""
    body = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", body, flags=re.DOTALL | re.IGNORECASE)
    body = re.sub(r"<[^>]+>", " ", body)
    body = html.unescape(body)
    return re.sub(r"\s+", " ", body).strip()


def _decode_response_body(resp: requests.Response, max_bytes: int = 262144) -> str:
    """レスポンスボディを適切な文字コードでデコードする。

    日本語サイトは Shift-JIS / EUC-JP の場合があるため、
    UTF-8 で試みてから apparent_encoding にフォールバックする。
    """
    raw = resp.content[:max_bytes]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        encoding = resp.apparent_encoding or "shift_jis"
        return raw.decode(encoding, errors="replace")


def fetch_page(url: str) -> tuple[str, str, str]:
    """URL を取得して (final_url, page_title, page_text) を返す。

    SSRF 対策（プライベート IP 拒否）付き。失敗時は (url, url, "") を返す。
    """
    try:
        resp = safe_get(url, max_redirects=5, timeout=6)
        body = _decode_response_body(resp)
        m = re.search(r"<title[^>]*>(.*?)</title>", body, re.IGNORECASE | re.DOTALL)
        page_title = html.unescape(m.group(1).strip()) if m else url
        page_text = _extract_page_text(body)[:PAGE_TEXT_MAX_CHARS]
        return resp.url, page_title, page_text
    except Exception as e:
        logger.warning(f"Page fetch failed for {url}: {e}")
        return url, url, ""
