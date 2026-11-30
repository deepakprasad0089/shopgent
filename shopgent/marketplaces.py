"""Best-effort marketplace listing lookup backed by live Tavily web search."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from urllib.parse import urlparse


MARKETPLACES = {
    "amazon.in": "Amazon.in",
    "flipkart.com": "Flipkart",
}

_GENERIC_TITLE_WORDS = {
    "the", "and", "with", "phone", "phones", "smartphone", "smartphones", "mobile", "mobiles",
    "laptop", "laptops", "tablet", "tablets", "product", "india", "review", "reviews", "buy", "online",
}
_ACCESSORY_MARKERS = (
    "screen protector", "tempered glass", "phone case", "mobile case", "back cover", "protective case",
    "replacement battery", "compatible with", "case for", "cover for", "charger for",
)


def _domain(url: str) -> str:
    return urlparse(str(url or "")).netloc.lower().removeprefix("www.")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").casefold())


def _token_pattern(token: str) -> str:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(gb|tb|mb|kg|mah|mp|hz|ml|l|inch|in)", token)
    return rf"{re.escape(match.group(1))}\s*{re.escape(match.group(2))}" if match else re.escape(token)


def _exact_product_match(product: dict, text: str) -> bool:
    title = str(product.get("title") or "").strip()
    haystack = f" {str(text or '').casefold()} "
    if not title or not haystack.strip():
        return False
    tokens = [token for token in _tokens(title) if token not in _GENERIC_TITLE_WORDS]
    if not tokens or not all(re.search(rf"(?<![a-z0-9]){_token_pattern(token)}(?![a-z0-9])", haystack) for token in tokens):
        return False
    title_numbers = [token for token in tokens if any(char.isdigit() for char in token)]
    if not title_numbers:
        return False

    highlights = product.get("highlights") or {}
    for key, value in highlights.items():
        if not re.search(r"ram|storage|memory|capacity|volume|size|colour|color", str(key), re.IGNORECASE):
            continue
        value_text = str(value)
        numeric_variants = re.findall(r"(?<![a-z0-9])\d+(?:\.\d+)?\s*(?:gb|tb|mb|kg|mah|mp|hz|ml|l|inch|in)\b", value_text, re.IGNORECASE)
        required = [re.sub(r"\s+", r"\\s*", token.strip().casefold()) for token in numeric_variants if any(char.isdigit() for char in token)]
        color_variants = []
        if re.search(r"colour|color", str(key), re.IGNORECASE):
            if value_text.strip().casefold() not in {"not available", "unknown", "various", "multiple", "not specified"}:
                color_variants = [token for token in _tokens(value_text) if not any(char.isdigit() for char in token) and token not in {"and", "or", "colour", "color"}]
        if any(not re.search(rf"(?<![a-z0-9]){token}(?![a-z0-9])", haystack) for token in required + color_variants):
            return False

    lead = haystack[:260]
    return not any(marker in lead for marker in _ACCESSORY_MARKERS)


def _listing_context(product: dict, text: str, before: int = 240, after: int = 520) -> tuple[str, int]:
    tokens = [token for token in _tokens(product.get("title", "")) if any(char.isdigit() for char in token)]
    text = str(text or "")
    for token in tokens:
        match = re.search(rf"(?<![a-z0-9]){_token_pattern(token)}(?![a-z0-9])", text, re.IGNORECASE)
        if match:
            start = max(0, match.start() - before)
            end = min(len(text), match.start() + after)
            return text[start:end], match.start() - start
    return text[:before + after], 0


# Scope commerce extraction to the exact listing snippet, not page recommendations.
def _extract_price(text: str, anchor: Optional[int] = None) -> Optional[float]:
    currency_pattern = re.compile(r"(?:INR\s*|Rs\.?\s*|" + re.escape(chr(8377)) + r")([0-9][0-9,]*(?:\.\d{1,2})?)", re.IGNORECASE)
    values = []
    text = str(text or "")
    for match in currency_pattern.finditer(text):
        before = text[max(0, match.start() - 30):match.start()].casefold()
        after = text[match.end():match.end() + 30].casefold()
        compact_before = re.sub(r"[^a-z]", "", before)
        if "mrp" in compact_before or any(term in before for term in ("list price", "was", "emi", "installment", "bank offer", "coupon", "delivery", "shipping", "save")):
            continue
        if any(term in after for term in ("/month", "per month", "emi", "installment", "delivery", "shipping")):
            continue
        try:
            value = float(match.group(1).replace(",", ""))
        except ValueError:
            continue
        if value > 0:
            distance = abs(match.start() - anchor) if anchor is not None else match.start()
            values.append((distance, value))
    return min(values, key=lambda item: item[0])[1] if values else None


def _extract_mrp(text: str) -> Optional[float]:
    pattern = r"(?:M\.?\s*R\.?\s*P\.?|list price|regular price|was)\D{0,24}(?:INR\s*|Rs\.?\s*|\u20b9)([0-9][0-9,]*(?:\.\d{1,2})?)"
    match = re.search(pattern, str(text or ""), re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _extract_rating(text: str) -> tuple[Optional[float], Optional[float], Optional[int], Optional[int]]:
    text = str(text or "")
    rating_match = re.search(r"\b(\d(?:\.\d{1,2})?)\s*(?:out of\s*5|/\s*5|stars?)\b", text, re.IGNORECASE)
    compact_pattern = r"\b(\d(?:\.\d{1,2})?)\s*(?:\||\u00b7|\u2022)\s*([\d,.]+\s*[kK]?)\s*(?:ratings|reviews)\b"
    compact = re.search(compact_pattern, text, re.IGNORECASE)
    rating = float(rating_match.group(1)) if rating_match else float(compact.group(1)) if compact else None

    def count_for(label: str) -> Optional[int]:
        match = re.search(rf"\b([\d,.]+\s*[kK]?)\s*{label}\b", text, re.IGNORECASE)
        raw = match.group(1) if match else compact.group(2) if compact and label == "ratings" else None
        if raw is None:
            return None
        raw = re.sub(r"\s+", "", raw).replace(",", "")
        multiplier = 1000 if raw.casefold().endswith("k") else 1
        try:
            return int(float(raw.rstrip("kK")) * multiplier)
        except ValueError:
            return None

    if rating is not None and not 0 < rating <= 5:
        rating = None
    return rating, 5.0 if rating is not None else None, count_for("ratings"), count_for("reviews")


def _listing_url_is_product_page(marketplace_domain: str, url: str) -> bool:
    parsed = urlparse(url)
    path = parsed.path.casefold()
    if marketplace_domain == "amazon.in":
        return bool(re.search(r"/(?:dp|gp/(?:product|aw/d))/[a-z0-9]{8,}(?:/|$)", path))
    if marketplace_domain == "flipkart.com":
        return "/p/itm" in path or bool(re.search(r"/p/[a-z0-9]{8,}", path))
    return False


def _seller(text: str) -> Optional[str]:
    match = re.search(r"(?:sold by|seller|ships from)\s*[:\-]?\s*([A-Z0-9][A-Z0-9 &()._-]{1,60})", str(text or ""), re.IGNORECASE)
    return re.sub(r"\s+", " ", match.group(1)).strip(" .|,") if match else None


def _availability(text: str) -> str:
    lower = str(text or "").casefold()
    if any(phrase in lower for phrase in ("currently unavailable", "out of stock", "sold out", "not available")):
        return "out_of_stock"
    if any(phrase in lower for phrase in ("in stock", "available now", "add to cart", "buy now", "available to ship")) or re.search(r"only\s+\d+\s+left", lower):
        return "in_stock"
    return "unknown"


def _listing_record(marketplace: str, result: dict, now: str, product: dict) -> dict:
    url = str(result.get("url") or "")
    # Search result title/snippet is attached to the result URL. raw_content can
    # include related products, recommendations, or page navigation, so exclude it.
    text = f"{result.get('title', '')} {result.get('content', '')}"
    context, anchor = _listing_context(product, text)
    current = _extract_price(context, anchor)
    mrp = _extract_mrp(context)
    rating, scale, rating_count, review_count = _extract_rating(context)
    percent_match = re.search(r"\b(\d{1,2})\s*%\s*off\b", context, re.IGNORECASE)
    discount = float(percent_match.group(1)) if percent_match else (
        round((mrp - current) * 100 / mrp, 2) if current is not None and mrp is not None and mrp > current else None
    )
    return {
        "marketplace": marketplace,
        "listing_url": url,
        "current_price": current,
        "currency": "INR",
        "mrp": mrp,
        "discount_percent": discount,
        "rating": rating,
        "rating_scale": scale,
        "ratings_count": rating_count,
        "reviews_count": review_count,
        "seller": _seller(context),
        "availability": _availability(context),
        "last_verified_at": now,
        "source_title": str(result.get("title") or marketplace),
        "data_source": "Tavily web search result",
    }


def lookup_product_marketplaces(
    client: Any,
    product: dict,
    search: Callable[..., dict],
) -> list[dict]:
    """Search Amazon.in and Flipkart independently and return one exact listing per site."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    title = str(product.get("title") or "").strip()
    variant_terms = " ".join(
        str(value) for key, value in (product.get("highlights") or {}).items()
        if re.search(r"ram|storage|memory|capacity|volume|size|colour|color", str(key), re.IGNORECASE)
    )
    exact_query = f'"{title}" {variant_terms} buy price rating'.strip()
    listing_options = []
    for domain, marketplace in MARKETPLACES.items():
        unavailable = {
            "marketplace": marketplace,
            "listing_url": None,
            "current_price": None,
            "currency": "INR",
            "mrp": None,
            "discount_percent": None,
            "rating": None,
            "rating_scale": None,
            "ratings_count": None,
            "reviews_count": None,
            "seller": None,
            "availability": "not_found",
            "last_verified_at": now,
            "source_title": None,
            "data_source": "Tavily web search result",
        }
        try:
            response = search(
                client,
                query=exact_query,
                max_results=6,
                include_domains=[domain],
                include_domains_mode="prefer",
                country="india",
                include_raw_content="markdown",
            )
        except Exception:
            unavailable["availability"] = "search_unavailable"
            listing_options.append(unavailable)
            continue

        candidates = []
        seen = set()
        for result in response.get("results") or []:
            url = str(result.get("url") or "").strip()
            if _domain(url) != domain or not _listing_url_is_product_page(domain, url):
                continue
            if url.casefold() in seen:
                continue
            seen.add(url.casefold())
            # Identity and variant checks must match the retailer result title or
            # snippet; a model mention elsewhere in full-page raw text is unsafe.
            text = f"{result.get('title', '')} {result.get('content', '')}"
            if not _exact_product_match(product, text):
                continue
            candidates.append(_listing_record(marketplace, result, now, product))
        if candidates:
            # Prefer an in-stock option with a visible price; otherwise preserve the
            # first exact product listing even when commerce details are unavailable.
            candidates.sort(key=lambda item: (
                item["availability"] != "in_stock",
                item["current_price"] is None,
            ))
            listing_options.append(candidates[0])
        else:
            listing_options.append(unavailable)
    return listing_options


def eligible_marketplace_listing(listing: dict) -> bool:
    return bool(listing.get("listing_url") and listing.get("availability") != "search_unavailable")
