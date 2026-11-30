"""External service clients and LangGraph node implementations."""
from __future__ import annotations
import json, logging, os, re, smtplib, time
import requests
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault("USER_AGENT", "ShoppingAgent/1.0")
from langsmith import traceable
from googleapiclient.discovery import build
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient
from .marketplaces import eligible_marketplace_listing, lookup_product_marketplaces
from .schemas import EmailRecommendation, ListOfProductReviews, ProductComparison, State

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _traced_tavily_search(client: TavilyClient, **search_options: Any) -> dict:
    """Trace search inputs/results without exposing the Tavily client or API key."""
    query = search_options.pop("query", "")

    @traceable(name="Tavily web search", run_type="tool")
    def invoke_search(search_query: str, options: dict) -> dict:
        return client.search(query=search_query, **options)

    return invoke_search(query, search_options)


def _invoke_traced_stage(stage_id: str, node, state: dict) -> dict:
    """Trace a workflow stage while omitting the user's email from trace inputs."""
    safe_inputs = {key: value for key, value in state.items() if key != "email"}

    @traceable(name=f"Shopgent {stage_id}", run_type="chain")
    def invoke_stage(_inputs: dict) -> dict:
        return node(state)

    return invoke_stage(safe_inputs)


def _parse_budget_from_query(query: str) -> Optional[dict]:
    text = query.lower()
    rupee = chr(8377)
    euro = chr(8364)
    pound = chr(163)
    currency_tokens = r"(?:rs\.?|inr|usd|eur|gbp|cad|aud|\$|" + re.escape(rupee) + re.escape(euro) + re.escape(pound) + r")?"
    amount = r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(k|thousand|lakh|lac|l)?\b"
    match = re.search(r"(?:under|below|less than|up to|upto|within|maximum|max|budget(?: of)?|<=|<)\s*" + currency_tokens + r"\s*" + amount, text, re.IGNORECASE)
    if not match:
        explicit_currency = re.search(r"(?:rs\.?|inr|usd|eur|gbp|cad|aud|\$|" + re.escape(rupee) + re.escape(euro) + re.escape(pound) + r")\s*" + amount, text, re.IGNORECASE)
        match = explicit_currency
    if not match:
        return None
    raw_amount = float(match.group(1).replace(",", ""))
    unit = (match.group(2) or "").lower()
    multiplier = 100000 if unit in {"lakh", "lac", "l"} else 1000 if unit in {"k", "thousand"} else 1
    currency = "INR"
    if "$" in text or re.search(r"\b(?:usd|dollars?)\b", text):
        currency = "USD"
    elif euro in text or re.search(r"\b(?:eur|euros?)\b", text):
        currency = "EUR"
    elif pound in text or re.search(r"\b(?:gbp|pounds?)\b", text):
        currency = "GBP"
    elif rupee in text or re.search(r"\b(?:inr|rs\.?|rupees?)\b", text):
        currency = "INR"
    return {"maximum": raw_amount * multiplier, "currency": currency}


def _source_domain(url: str) -> str:
    return urlparse(str(url or "")).netloc.lower().removeprefix("www.")


def _is_marketplace_domain(domain: str) -> bool:
    domain = str(domain or "").lower().removeprefix("www.")
    retail_domains = (
        "amazon.in", "flipkart.com", "croma.com", "reliancedigital.in", "vijaysales.com",
        "tatacliq.com", "myntra.com", "nykaa.com", "jiomart.com", "bigbasket.com",
        "bestbuy.com", "walmart.com", "target.com", "ebay.com", "newegg.com",
        "aliexpress.com", "etsy.com",
    )
    return any(domain == retail or domain.endswith(f".{retail}") for retail in retail_domains)


def _is_primary_marketplace_domain(domain: str) -> bool:
    domain = str(domain or "").lower().removeprefix("www.")
    return any(domain == root or domain.endswith(f".{root}") for root in ("amazon.in", "flipkart.com"))


def _extract_marketplace_rating(text: str, product_title: str) -> Optional[tuple[float, float, int]]:
    """Read explicit retailer rating and review-count text without inferring values."""
    text = re.sub(r"\s+", " ", str(text or ""))
    product_span = _product_match_span(text, product_title)
    if not product_span:
        return None
    text = text[max(0, product_span[0] - 160):product_span[0] + 900]
    rating_match = re.search(
        r"\b(\d(?:\.\d{1,2})?)\s*(?:out of\s*5|/\s*5|stars?)\b",
        text,
        re.IGNORECASE,
    )
    compact_marketplace_match = re.search(
        r"\b(\d(?:\.\d{1,2})?)\s*[|·•]\s*([\d,]+(?:\.\d+)?\s*[kK]?)\s*(?:ratings|reviews)\b",
        text,
        re.IGNORECASE,
    )
    if not rating_match and compact_marketplace_match:
        rating_text = compact_marketplace_match.group(1)
    else:
        rating_text = rating_match.group(1) if rating_match else None
    count_match = re.search(
        r"\b([\d,]+(?:\.\d+)?\s*[kK]?)\s*(?:global\s*)?(?:ratings|reviews)\b",
        text,
        re.IGNORECASE,
    )
    count_text = count_match.group(1) if count_match else compact_marketplace_match.group(2) if compact_marketplace_match else None
    if not rating_text or not count_text:
        return None
    try:
        rating = float(rating_text)
        raw_count = re.sub(r"\s+", "", count_text).replace(",", "")
        multiplier = 1000 if raw_count.casefold().endswith("k") else 1
        review_count = int(float(raw_count.rstrip("kK")) * multiplier)
    except (TypeError, ValueError):
        return None
    if not (0 < rating <= 5) or review_count <= 0:
        return None
    return rating, 5.0, review_count


def _classify_source_domain(domain: str) -> str:
    domain = str(domain or "").lower().removeprefix("www.")
    if _is_marketplace_domain(domain):
        return "marketplace"
    if domain == "reddit.com" or domain.endswith(".reddit.com") or domain == "youtube.com" or domain.endswith(".youtube.com"):
        return "community and video"
    return "independent review"


def _product_core_tokens(product_title: str) -> List[str]:
    generic_terms = {"the", "and", "with", "phone", "smartphone", "mobile", "laptop", "tablet", "bag", "backpack", "under", "review", "reviews", "india", "5g", "4g", "gb", "tb", "ram", "black", "blue", "white", "green", "pro", "max", "plus", "ultra"}
    return [token for token in re.findall(r"[a-z0-9]+", str(product_title or "").casefold()) if len(token) > 1 and token not in generic_terms]


def _product_generation_identity(product_title: str) -> Optional[tuple[str, tuple[int, ...]]]:
    """Extract model-number order only for titles with the same named family."""
    tokens = _product_core_tokens(product_title)
    version_numbers = []
    family_tokens = []
    for token in tokens:
        if re.fullmatch(r"\d+(?:gb|tb|mah|hz|mp|w)", token):
            continue
        numbers = re.findall(r"\d+", token)
        for number in numbers:
            value = int(number)
            if not 2000 <= value <= 2100:
                version_numbers.append(value)
        family_tokens.append(re.sub(r"\d+", "", token))
    family = "".join(token for token in family_tokens if token)
    if not family or not version_numbers:
        return None
    return family, tuple(version_numbers)


def _product_match_span(text: str, product_title: str) -> Optional[tuple[int, int]]:
    tokens = _product_core_tokens(product_title)
    if not tokens:
        return None
    # Require the distinctive model number before accepting a shared family name.
    # This prevents A1 retailer evidence from being attached to an A2 product.
    for token in tokens:
        if any(char.isdigit() for char in token):
            match = re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", str(text or ""), flags=re.IGNORECASE)
            if match:
                return match.span()
    for token_count in range(len(tokens), 1, -1):
        parts = [rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])" for token in tokens[:token_count]]
        pattern = r".{0,32}?".join(parts)
        match = re.search(pattern, str(text or ""), flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.span()
    return None


def _mentions_product(text: str, product_title: str) -> bool:
    return _product_match_span(text, product_title) is not None


def _source_title_conflicts(source_title: str, product_title: str) -> bool:
    product_tokens = _product_core_tokens(product_title)
    model_numbers = {token for token in product_tokens if any(char.isdigit() for char in token)}
    if not model_numbers:
        return False
    source_tokens = set(re.findall(r"[a-z0-9]+", str(source_title or "").casefold()))
    product_words = {token for token in product_tokens if not any(char.isdigit() for char in token)}
    shared_model_words = product_words.intersection(source_tokens)
    source_numbers = {token for token in source_tokens if any(char.isdigit() for char in token)}
    return len(shared_model_words) >= 2 and bool(source_numbers) and not model_numbers.intersection(source_numbers)


def _source_evidence_excerpt(content: str, product_title: str, limit: int = 420) -> Optional[str]:
    text = re.sub(r"\s+", " ", str(content or "")).strip()
    if len(text) < 100:
        return None
    match_span = _product_match_span(text, product_title)
    if not match_span:
        return None
    start = match_span[0]
    text = text[start : start + limit]
    return text if len(text) >= 100 else None


def _product_fits_query_budget(product: dict, budget: dict) -> bool:
    price_text = str(product.get("price") or "").strip()
    if not price_text:
        return False
    rupee, euro, pound = chr(8377), chr(8364), chr(163)
    price_currency = None
    if rupee in price_text or re.search(r"\b(?:INR|Rs\.?|rupees?)\b", price_text, re.IGNORECASE):
        price_currency = "INR"
    elif "$" in price_text or re.search(r"\b(?:USD|dollars?)\b", price_text, re.IGNORECASE):
        price_currency = "USD"
    elif euro in price_text or re.search(r"\b(?:EUR|euros?)\b", price_text, re.IGNORECASE):
        price_currency = "EUR"
    elif pound in price_text or re.search(r"\b(?:GBP|pounds?)\b", price_text, re.IGNORECASE):
        price_currency = "GBP"
    if price_currency and price_currency != budget["currency"]:
        return False
    values = []
    for match in re.finditer(r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(k|thousand|lakh|lac|l)?\b", price_text, re.IGNORECASE):
        value = float(match.group(1).replace(",", ""))
        unit = (match.group(2) or "").lower()
        values.append(value * (100000 if unit in {"lakh", "lac", "l"} else 1000 if unit in {"k", "thousand"} else 1))
    return bool(values) and max(values) <= budget["maximum"]


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
GMAIL_USER = os.getenv("GMAIL_USER")
GMAIL_PASS = os.getenv("GMAIL_PASS")

EMAIL_TEMPLATE_PROMPT = """
You are an expert email content writer.

Generate an email recommendation based on the following inputs:
- Product Name: {product_name}
- Justification Line: {justification_line}
- User Query: "{user_query}" (a general idea of the user's interest)

Return your output in the following JSON format:
{format_instructions}
"""


EMAIL_HTML_TEMPLATE = """
<html>
  <body style="font-family: Arial, sans-serif; line-height: 1.5;">
    <h2>{heading}</h2>
    <p><strong>Our Top Pick:</strong> {product_name}</p>
    <p>{justification}</p>
    {youtube_section}
    <hr />
    <p style="font-size: 12px; color: #666;">Shopgent • Generated recommendation</p>
  </body>
</html>
"""



def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is not set. Add it to your environment or a .env file.")
    return value


def build_llm():
    """Build Gemini as primary and OpenRouter as its invocation fallback."""
    gemini_key = GOOGLE_API_KEY
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    if not gemini_key and not openrouter_key:
        raise ValueError("Set GOOGLE_API_KEY (or GEMINI_API_KEY), or OPENROUTER_API_KEY.")

    openrouter_runnable = None
    if openrouter_key:
        def invoke_openrouter(input, config=None, **kwargs):
            max_output_tokens = kwargs.pop("max_output_tokens", None)
            if max_output_tokens is not None:
                kwargs.setdefault("max_tokens", max_output_tokens)

            if hasattr(input, "to_messages"):
                prompt_messages = input.to_messages()
            elif isinstance(input, (list, tuple)):
                prompt_messages = input
            else:
                prompt_messages = [input]

            messages = []
            role_map = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}
            for message in prompt_messages:
                if isinstance(message, str):
                    messages.append({"role": "user", "content": message})
                    continue
                role = role_map.get(getattr(message, "type", ""), "user")
                item = {"role": role, "content": message.content}
                tool_call_id = getattr(message, "tool_call_id", None)
                if tool_call_id:
                    item["tool_call_id"] = tool_call_id
                messages.append(item)

            request_body = {
                "model": os.getenv("OPENROUTER_MODEL", "openrouter/free"),
                "messages": messages,
                "temperature": float(os.getenv("OPENROUTER_TEMPERATURE", "0.2")),
                "response_format": {"type": "json_object"},
            }
            for name in ("max_tokens", "stop", "top_p", "frequency_penalty", "presence_penalty"):
                if name in kwargs:
                    request_body[name] = kwargs[name]

            if gemini_key:
                logger.info("Gemini failed; invoking OpenRouter fallback.")
            model = request_body["model"]
            logger.info("Sending OpenRouter request: model=%s json_mode=true", model)

            try:
                response = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openrouter_key}", "Content-Type": "application/json"},
                    json=request_body,
                    timeout=float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "90")),
                )
            except requests.RequestException as exc:
                status = exc.response.status_code if exc.response is not None else None
                body = exc.response.text[:1500] if exc.response is not None else ""
                body = body.replace(openrouter_key, "[REDACTED]")
                logger.exception(
                    "OpenRouter transport failed: model=%s status=%s error=%s",
                    model, status, str(exc).replace(openrouter_key, "[REDACTED]")[:1000],
                )
                raise RuntimeError(f"OpenRouter request failed (HTTP {status}): {body or exc}") from exc

            if not response.ok:
                body = response.text[:1500].replace(openrouter_key, "[REDACTED]")
                logger.error("OpenRouter returned HTTP %s: model=%s body=%s", response.status_code, model, body)
                raise RuntimeError(f"OpenRouter request failed (HTTP {response.status_code}): {body}")

            try:
                data = response.json()
            except ValueError as exc:
                body = response.text[:1000].replace(openrouter_key, "[REDACTED]")
                logger.exception("OpenRouter returned non-JSON response: model=%s status=%s", model, response.status_code)
                raise RuntimeError(f"OpenRouter returned invalid JSON (HTTP {response.status_code}): {body}") from exc

            choices = data.get("choices") or []
            choice = choices[0] if choices else {}
            message = choice.get("message") or {}
            content = message.get("content")
            if not content:
                served_model = data.get("model", "unknown")
                provider = data.get("provider", "unknown")
                finish_reason = choice.get("finish_reason", "unknown")
                usage = data.get("usage") or {}
                refusal = message.get("refusal")
                message_fields = sorted(message.keys()) if message else []
                error = data.get("error")
                logger.error(
                    "OpenRouter response had no text: requested_model=%s served_model=%s provider=%s "
                    "finish_reason=%s usage=%s message_fields=%s refusal=%s error=%s response_id=%s",
                    model, served_model, provider, finish_reason, usage, message_fields,
                    str(refusal)[:300] if refusal else None,
                    str(error)[:700] if error else None,
                    data.get("id"),
                )
                raise ValueError(
                    f"OpenRouter returned no text (served_model={served_model}, provider={provider}, "
                    f"finish_reason={finish_reason}); see backend logs for response details."
                )

            logger.info(
                "OpenRouter response received: requested_model=%s served_model=%s provider=%s "
                "finish_reason=%s usage=%s response_id=%s",
                model, data.get("model", "unknown"), data.get("provider", "unknown"),
                choice.get("finish_reason", "unknown"), data.get("usage"), data.get("id"),
            )
            return AIMessage(content=content)

        openrouter_runnable = RunnableLambda(invoke_openrouter)

    if not gemini_key:
        return openrouter_runnable

    gemini = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        google_api_key=gemini_key,
        temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.2")),
    )
    if openrouter_runnable is None:
        return gemini

    def invoke_gemini(input, config=None, **kwargs):
        try:
            return gemini.invoke(input, config=config, **kwargs)
        except Exception as exc:
            detail = str(exc).replace(gemini_key, "[REDACTED]")[:1000]
            logger.warning("Gemini request failed; falling back to OpenRouter: %s: %s", type(exc).__name__, detail)
            raise

    return RunnableLambda(invoke_gemini).with_fallbacks([openrouter_runnable])


def build_tavily() -> TavilyClient:
    api_key = _require_env("TAVILY_API_KEY")
    return TavilyClient(api_key=api_key)


def build_youtube_client():
    if not YOUTUBE_API_KEY:
        return None
    return build("youtube", "v3", developerKey=YOUTUBE_API_KEY)


def send_email(recipient_email: str, subject: str, body_html: str) -> None:
    """Send an email using Gmail SMTP (requires GMAIL_USER and GMAIL_PASS)."""
    if not GMAIL_USER or not GMAIL_PASS:
        raise ValueError("GMAIL_USER/GMAIL_PASS not set; cannot send email.")

    smtp_server = "smtp.gmail.com"
    smtp_port = 587

    message = MIMEMultipart()
    message["From"] = GMAIL_USER
    message["To"] = recipient_email
    message["Subject"] = subject
    message.attach(MIMEText(body_html, "html"))

    with smtplib.SMTP(smtp_server, smtp_port) as server:
        server.starttls()
        server.login(GMAIL_USER, GMAIL_PASS)
        server.send_message(message)


def load_blog_content(page_url: str) -> str:
    try:
        loader = WebBaseLoader(
            web_paths=[page_url],
            bs_get_text_kwargs={"separator": " ", "strip": True},
        )
        loaded_content = loader.load()
        return " ".join(doc.page_content for doc in loaded_content)
    except Exception as e:
        print(f"Error loading blog content from URL {page_url}: {e}")
        return ""


def tavily_search_node_factory(tavily_client: TavilyClient):
    def tavily_search_node(state: State) -> Dict[str, Any]:
        query = state.get("query", "")
        if not query:
            return {"blogs_content": [], "_activities": [{"message": "No product search query was provided."}]}

        activities = []
        try:
            max_results = max(6, int(os.getenv("TAVILY_MAX_RESULTS", "12")))
            budget = _parse_budget_from_query(query)
            search_terms = query
            if budget:
                search_terms += f" under {budget['currency']} {budget['maximum']:,.0f}"
            is_phone_query = bool(re.search(r"\b(phone|phones|smartphone|smartphones|mobile|mobiles|handset|handsets)\b", query, re.IGNORECASE))
            if is_phone_query:
                search_terms += " latest current-generation phones recently launched"
            marketplace_limit = max(3, round(max_results * 0.33))
            review_limit = max(4, round(max_results * 0.42))
            community_limit = max(2, max_results - marketplace_limit - review_limit)
            search_lanes = [
                ("marketplace", f"{search_terms} customer reviews ratings price India", marketplace_limit, True),
                ("independent review", f"{search_terms} expert review hands-on testing comparison India", review_limit, False),
                ("community and video", f"{search_terms} Reddit discussion buyer experience YouTube video review", community_limit, False),
            ]
            results: List[dict] = []
            seen_result_urls = set()
            lane_counts = {lane: [] for lane, _, _, _ in search_lanes}
            try:
                for lane, lane_query, lane_limit, marketplace_only in search_lanes:
                    try:
                        options = {
                            "query": lane_query,
                            "max_results": lane_limit,
                            "country": "india",
                            "include_raw_content": "markdown",
                        }
                        if marketplace_only:
                            options.update({
                                "include_domains": ["amazon.in", "flipkart.com"],
                                "include_domains_mode": "prefer",
                            })
                        response = _traced_tavily_search(tavily_client, **options)
                        for item in response.get("results") or []:
                            item_url = str(item.get("url") or "").strip()
                            if not item_url:
                                continue
                            item_domain = _source_domain(item_url)
                            actual_lane = _classify_source_domain(item_domain)
                            if lane != "marketplace" and actual_lane == "marketplace":
                                continue
                            item_key = item_url.rstrip("/").casefold()
                            if item_key in seen_result_urls:
                                continue
                            seen_result_urls.add(item_key)
                            results.append({**item, "_search_lane": actual_lane})
                            lane_counts[actual_lane].append(item_domain)
                    except Exception as search_error:
                        logger.warning("%s search failed: %s", lane, search_error)

                for lane in ("marketplace", "independent review", "community and video"):
                    domains = lane_counts[lane]
                    unique_domains = sorted(set(domains))
                    activities.append({
                        "message": f"{lane.title()} search returned {len(domains)} page(s) from {len(unique_domains)} domain(s): {', '.join(unique_domains) or 'none' }.",
                    })
                activities.append({
                    "message": "Products are ranked by product-matching citation count across distinct domains; sourced Amazon.in and Flipkart ratings and review counts break ties when available.",
                })
            except Exception as search_error:
                logger.exception("Product discovery searches failed: %s", search_error)
                activities.append({"message": "One or more source searches failed; using any results already collected."})
            if not results:
                activities.append({"message": "No pages were found across marketplaces, independent reviews, or community/video search."})
                return {"blogs_content": [], "_activities": activities}
            blogs_content: List[dict] = []
            for blog in results:
                blog_url = blog.get("url") or ""
                if not blog_url:
                    continue
                # Prefer Tavily's extracted page text; it can retrieve sources
                # that reject the direct WebBaseLoader TLS connection.
                content = blog.get("raw_content") or ""
                if not content:
                    content = load_blog_content(blog_url)
                snippet_used = False
                if not content:
                    content = blog.get("content") or ""
                    if content:
                        snippet_used = True
                        print(f"Using Tavily search snippet for {blog_url} after page extraction failed.")
                if not content:
                    activities.append({"message": "Could not read review content from a result page.", "source_title": blog.get("title", ""), "source_url": blog_url, "source_domain": urlparse(blog_url).netloc})
                    continue
                activities.append({
                    "message": f"Using a search snippet from {blog.get('_search_lane', 'web search')}" if snippet_used else f"Read {blog.get('_search_lane', 'web search')} source",
                    "source_title": blog.get("title", "") or urlparse(blog_url).netloc,
                    "source_url": blog_url,
                    "source_domain": urlparse(blog_url).netloc,
                })
                blogs_content.append(
                    {
                        "title": blog.get("title", ""),
                        "url": blog_url,
                        "content": content,
                        "search_lane": blog.get("_search_lane", "web search"),
                        "score": blog.get("score", 0.0),
                    }
                )

            activities.append({"message": f"Ready to extract products from {len(blogs_content)} review page(s)."})
            return {"blogs_content": blogs_content, "_activities": activities}
        except Exception as e:
            print(f"Error with Tavily search: {e}")
            return {"blogs_content": [], "_activities": [{"message": "The review search could not be completed."}]}

    return tavily_search_node


def schema_mapping_node_factory(llm, tavily_client: Optional[TavilyClient] = None):
    def schema_mapping_node(state: State) -> Dict[str, Any]:
        max_product_sources = max(4, min(8, int(os.getenv("PRODUCT_SOURCE_MAX_DOMAINS", "6"))))
        blogs_content = state.get("blogs_content") or []
        if not blogs_content:
            print("No blog content available; schema extraction skipped.")
            return {"product_schema": []}

        # Keep extraction prompts small enough for providers with tighter TPM limits.
        # URLs and titles are preserved; long article bodies are trimmed per source.
        max_blog_chars = max(1000, int(os.getenv("SCHEMA_MAX_BLOG_CHARS", "3000")))
        blogs_content = [
            {
                **blog,
                "content": (blog.get("content") or "")[:max_blog_chars],
            }
            for blog in blogs_content
        ]

        max_retries = int(os.getenv("SCHEMA_MAX_RETRIES", "2"))
        wait_time = int(os.getenv("SCHEMA_RETRY_WAIT_SECONDS", "30"))
        budget = _parse_budget_from_query(state.get("query", ""))
        last_candidate_count = 0

        prompt_template = """
You extract product facts from review pages for the user's exact request.
User request: {user_query}
Only include products of the requested product type. Never invent product models, prices, ratings, or review details. Extract a price only when the source states it clearly, including its currency. Prefer named, current products that have clear buyer review evidence.
Treat model variants as different products. Before attaching a price, rating, specification, or source to a product, verify that the evidence names that exact model or model number. Never transfer details between similar models such as Edge 60 and Edge 70 just because they appear on the same page. Cite the exact supplied source page that contains the matching model and details.
Prefer currently sold, current-generation products. When the supplied sources explicitly identify a newer successor in the same product family and verify that successor is currently available within the user's budget, exclude the superseded generation from the shortlist unless the user specifically asks for the older model. Do not infer that a model is newer from its number alone; use explicit source evidence.

For each matching product explicitly mentioned in the sources, populate the `products` array with:
- title
- url
- sources (list every supplied page that explicitly names this exact product and supports its price/specifications/review claims; each item must contain that page's exact title and URL from the supplied pages; do not cite pages that only mention the product in passing)
- content (concise summary)
- price (exact price and currency if stated; otherwise null)
- pros (only when supported by the source; otherwise an empty list)
- cons (only when supported by the source; otherwise an empty list)
- highlights (only stated key specifications/features; otherwise an empty object)
- review_count (exact number of reviews if stated; otherwise null)
- score (exact numeric source rating if stated; otherwise null)
- score_scale (the source rating denominator, for example 5 for 4.5/5 or 10 for 7.9/10; otherwise null)
- score_source_url (exact URL from the supplied pages that states the rating and review count for this exact model; otherwise null)
- marketplace_ratings (one exact rating/scale/review_count/source_url record for Amazon.in and/or Flipkart when that retailer explicitly provides it for this exact model; return every available platform separately, never average or convert the source values)

Extract up to 8 distinct eligible product models across all supplied pages. Continue through the pages and include each relevant model with source evidence; do not stop after the first product. Do not duplicate the same model.

### Blogs Content:
{blogs_content}

Return ONLY valid JSON matching:
{format_instructions}
"""

        parser = JsonOutputParser(pydantic_object=ListOfProductReviews)
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["blogs_content", "user_query"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        for attempt in range(1, max_retries + 1):
            try:
                chain = prompt | llm | parser
                response = chain.invoke({"blogs_content": blogs_content, "user_query": state.get("query", "")})
                products = response.get("products") or []
                allowed_sources = {
                    str(blog.get("url") or "").strip().rstrip("/").casefold(): {
                        "title": blog.get("title") or urlparse(blog.get("url") or "").netloc,
                        "url": str(blog.get("url") or "").strip(),
                        "content": blog.get("content", ""),
                    }
                    for blog in blogs_content if blog.get("url")
                }
                for product in products:
                    rating_source_url = product.get("score_source_url")
                    cited_urls = [
                        rating.get("source_url") for rating in product.get("marketplace_ratings") or []
                        if isinstance(rating, dict) and rating.get("source_url")
                    ]
                    if rating_source_url:
                        cited_urls.append(rating_source_url)
                    cited_urls.extend(source.get("url") for source in product.get("sources") or [] if isinstance(source, dict))
                    cited_urls.append(product.get("url"))
                    verified_sources = []
                    seen_source_urls = set()
                    seen_source_domains = set()
                    for cited_url in cited_urls:
                        source_key = str(cited_url or "").strip().rstrip("/").casefold()
                        source = allowed_sources.get(source_key)
                        source_domain = _source_domain(source["url"]) if source else ""
                        source_text = f"{source.get('title', '')} {source.get('content', '')}" if source else ""
                        evidence = _source_evidence_excerpt(source.get("content", ""), product.get("title", "")) if source and not _source_title_conflicts(source.get("title", ""), product.get("title", "")) and _mentions_product(source_text, product.get("title", "")) else None
                        if source and evidence and source_key not in seen_source_urls and source_domain not in seen_source_domains:
                            verified_sources.append({"title": source["title"], "url": source["url"], "evidence": evidence})
                            seen_source_urls.add(source_key)
                            seen_source_domains.add(source_domain)
                    product_key = re.sub(r"[^a-z0-9]", "", str(product.get("title") or "").casefold())
                    if len(product_key) >= 5:
                        for blog in blogs_content:
                            page_text = re.sub(
                                r"[^a-z0-9]", "",
                                f"{blog.get('title', '')} {blog.get('content', '')}".casefold(),
                            )
                            source_key = str(blog.get("url") or "").strip().rstrip("/").casefold()
                            source_domain = _source_domain(blog.get("url") or "")
                            source = allowed_sources.get(source_key)
                            evidence = _source_evidence_excerpt(source.get("content", ""), product.get("title", "")) if source and not _source_title_conflicts(source.get("title", ""), product.get("title", "")) and _mentions_product(page_text, product.get("title", "")) else None
                            if evidence and source_key not in seen_source_urls and source_domain not in seen_source_domains:
                                verified_sources.append({"title": source["title"], "url": source["url"], "evidence": evidence})
                                seen_source_urls.add(source_key)
                                seen_source_domains.add(source_domain)
                            if len(verified_sources) >= max_product_sources:
                                break
                    product["sources"] = verified_sources[:max_product_sources]
                    product["url"] = verified_sources[0]["url"] if verified_sources else None
                    rating_source_key = str(rating_source_url or "").strip().rstrip("/").casefold()
                    rating_source = allowed_sources.get(rating_source_key)
                    rating_source_text = f"{rating_source.get('title', '')} {rating_source.get('content', '')}" if rating_source else ""
                    rating_source_domain = _source_domain(rating_source["url"]) if rating_source else ""
                    valid_marketplace_ratings = []
                    rated_domains = set()
                    for marketplace_rating in product.get("marketplace_ratings") or []:
                        if not isinstance(marketplace_rating, dict):
                            continue
                        rating_url = str(marketplace_rating.get("source_url") or "").strip()
                        rating_key = rating_url.rstrip("/").casefold()
                        rating_source = allowed_sources.get(rating_key)
                        rating_domain = _source_domain(rating_url)
                        rating_text = f"{rating_source.get('title', '')} {rating_source.get('content', '')}" if rating_source else ""
                        try:
                            rating_value = float(marketplace_rating.get("rating"))
                            rating_scale = float(marketplace_rating.get("scale"))
                            rating_reviews = int(marketplace_rating.get("review_count"))
                        except (TypeError, ValueError):
                            continue
                        if (
                            not rating_source
                            or not _is_primary_marketplace_domain(rating_domain)
                            or _source_title_conflicts(rating_source.get("title", ""), product.get("title", ""))
                            or not _mentions_product(rating_text, product.get("title", ""))
                            or not (0 < rating_value <= rating_scale)
                            or rating_reviews <= 0
                            or rating_domain in rated_domains
                        ):
                            continue
                        valid_marketplace_ratings.append({
                            "source_url": rating_source["url"],
                            "rating": rating_value,
                            "scale": rating_scale,
                            "review_count": rating_reviews,
                        })
                        rated_domains.add(rating_domain)

                    legacy_rating_is_grounded = bool(
                        rating_source
                        and _is_primary_marketplace_domain(rating_source_domain)
                        and not _source_title_conflicts(rating_source.get("title", ""), product.get("title", ""))
                        and _mentions_product(rating_source_text, product.get("title", ""))
                    )
                    if legacy_rating_is_grounded:
                        try:
                            legacy_score = float(product.get("score"))
                            legacy_scale = float(product.get("score_scale"))
                            legacy_count = int(product.get("review_count"))
                            if 0 < legacy_score <= legacy_scale and legacy_count > 0 and rating_source_domain not in rated_domains:
                                valid_marketplace_ratings.append({
                                    "source_url": rating_source["url"],
                                    "rating": legacy_score,
                                    "scale": legacy_scale,
                                    "review_count": legacy_count,
                                })
                                rated_domains.add(rating_source_domain)
                        except (TypeError, ValueError):
                            pass

                    # Search snippets and retailer pages often state buyer ratings
                    # plainly even when the LLM omits their structured fields.
                    # Recover only explicit rating/count pairs from an exact-model
                    # Amazon.in or Flipkart page already present in the search set.
                    for source in blogs_content:
                        source_url = str(source.get("url") or "").strip()
                        source_domain = _source_domain(source_url)
                        if (
                            not _is_primary_marketplace_domain(source_domain)
                            or source_domain in rated_domains
                            or _source_title_conflicts(source.get("title", ""), product.get("title", ""))
                        ):
                            continue
                        source_text = f"{source.get('title', '')} {source.get('content', '')}"
                        if not _mentions_product(source_text, product.get("title", "")):
                            continue
                        extracted_rating = _extract_marketplace_rating(source_text, product.get("title", ""))
                        if not extracted_rating:
                            continue
                        rating_value, rating_scale, rating_reviews = extracted_rating
                        valid_marketplace_ratings.append({
                            "source_url": source_url,
                            "rating": rating_value,
                            "scale": rating_scale,
                            "review_count": rating_reviews,
                        })
                        rated_domains.add(source_domain)

                    product["marketplace_ratings"] = valid_marketplace_ratings
                    if valid_marketplace_ratings:
                        primary_rating = next(
                            (item for item in valid_marketplace_ratings if item["source_url"].rstrip("/").casefold() == rating_source_key),
                            valid_marketplace_ratings[0],
                        )
                        product["score"] = primary_rating["rating"]
                        product["score_scale"] = primary_rating["scale"]
                        product["review_count"] = primary_rating["review_count"]
                        product["score_source_url"] = primary_rating["source_url"]
                    else:
                        product["score"] = None
                        product["score_scale"] = None
                        product["review_count"] = None
                        product["score_source_url"] = None
                last_candidate_count = len(products)
                if products:
                    source_activities = []
                    if tavily_client:
                        generic_terms = {"the", "and", "with", "phone", "smartphone", "mobile", "laptop", "tablet", "bag", "backpack", "under", "review", "reviews", "india", "5g", "4g", "gb", "tb", "ram", "black", "blue", "white", "green", "pro", "max", "plus", "ultra"}
                        for product in products:
                            title = str(product.get("title") or "").strip()
                            if not title:
                                continue
                            current_sources = list(product.get("sources") or [])
                            if len(current_sources) >= max_product_sources:
                                continue
                            known_urls = {str(source.get("url") or "").rstrip("/").casefold() for source in current_sources}
                            known_domains = {_source_domain(source.get("url")) for source in current_sources}
                            tokens = [token for token in re.findall(r"[a-z0-9]+", title.casefold()) if len(token) > 1 and token not in generic_terms]
                            search_responses = []
                            try:
                                search_responses.append(_traced_tavily_search(tavily_client,
                                    query=f'"{title}" reviews ratings India',
                                    max_results=5,
                                    include_domains=["amazon.in", "flipkart.com"],
                                    include_domains_mode="prefer",
                                    country="india",
                                    include_raw_content="markdown",
                                ))
                            except Exception as exc:
                                logger.warning("Marketplace source lookup failed for %s: %s", title, exc)
                            try:
                                # A separate broad-web query seeks independent coverage;
                                # repeated marketplace variants do not count as corroboration.
                                search_responses.append(_traced_tavily_search(tavily_client,
                                    query=f'"{title}" review testing quality',
                                    max_results=8,
                                    country="india",
                                    include_raw_content="markdown",
                                ))
                            except Exception:
                                logger.exception("Independent source lookup failed for product %s", title)
                            for source_response in search_responses:
                                for result in source_response.get("results") or []:
                                    result_url = str(result.get("url") or "").strip()
                                    if not result_url.startswith("https://"):
                                        continue
                                    if _source_title_conflicts(result.get("title", ""), title):
                                        continue
                                    result_text = f"{result.get('title', '')} {result.get('content', '')} {result.get('raw_content', '')}"
                                    if not _mentions_product(result_text, title):
                                        continue
                                    raw_content = result.get("raw_content") or ""
                                    evidence_content = raw_content if _mentions_product(raw_content, title) else result.get("content", "")
                                    evidence = _source_evidence_excerpt(evidence_content, title)
                                    if not evidence:
                                        continue
                                    source_key = result_url.rstrip("/").casefold()
                                    result_domain = _source_domain(result_url)
                                    if source_key in known_urls or result_domain in known_domains:
                                        continue
                                    current_sources.append({
                                        "title": result.get("title") or result_domain,
                                        "url": result_url,
                                        "evidence": evidence,
                                    })
                                    known_urls.add(source_key)
                                    known_domains.add(result_domain)
                                    if len(current_sources) >= max_product_sources:
                                        break
                                if len(current_sources) >= max_product_sources:
                                    break
                            product["sources"] = current_sources[:max_product_sources]
                            if len(product["sources"]) > 1:
                                source_domains = sorted({_source_domain(source["url"]) for source in product["sources"]})
                                independent_source_domains = [domain for domain in source_domains if not _is_marketplace_domain(domain)]
                                marketplace_source_domains = len(source_domains) - len(independent_source_domains)
                                source_activities.append({
                                    "message": f"Found {len(source_domains)} product-specific domains for {title}: {len(independent_source_domains)} independent review/community and {marketplace_source_domains} marketplace ({', '.join(source_domains)}).",
                                    "source_title": product["sources"][-1]["title"],
                                    "source_url": product["sources"][-1]["url"],
                                    "source_domain": urlparse(product["sources"][-1]["url"]).netloc,
                                })
                    # The per-product retailer searches above add fresh pages after
                    # the first extraction pass. Read their explicit rating/count
                    # snippets here so they participate in the same Amazon+Flipkart
                    # blend instead of being ignored until a later search.
                    for product in products:
                        ratings = list(product.get("marketplace_ratings") or [])
                        rated_domains = {
                            _source_domain(item.get("source_url") or "")
                            for item in ratings if isinstance(item, dict) and item.get("source_url")
                        }
                        for source in product.get("sources") or []:
                            source_url = str(source.get("url") or "").strip()
                            source_domain = _source_domain(source_url)
                            if (
                                not _is_primary_marketplace_domain(source_domain)
                                or source_domain in rated_domains
                                or _source_title_conflicts(source.get("title", ""), product.get("title", ""))
                            ):
                                continue
                            source_text = f"{source.get('title', '')} {source.get('evidence', '')}"
                            if not _mentions_product(source_text, product.get("title", "")):
                                continue
                            extracted_rating = _extract_marketplace_rating(source_text, product.get("title", ""))
                            if not extracted_rating:
                                continue
                            rating_value, rating_scale, rating_reviews = extracted_rating
                            ratings.append({
                                "source_url": source_url,
                                "rating": rating_value,
                                "scale": rating_scale,
                                "review_count": rating_reviews,
                            })
                            rated_domains.add(source_domain)
                        product["marketplace_ratings"] = ratings
                    # Buying options are looked up separately on each retailer after
                    # independent product discovery; they never replace research citations.
                    marketplace_eligible_products = []
                    for product in products:
                        listings = lookup_product_marketplaces(tavily_client, product, _traced_tavily_search)
                        product["where_to_buy"] = listings
                        exact_listings = [item for item in listings if eligible_marketplace_listing(item)]
                        if not exact_listings:
                            source_activities.append({
                                "message": f"No exact Amazon.in or Flipkart product listing was verified for {product.get('title')}; excluded from recommendations.",
                            })
                            continue

                        current_prices = [
                            item["current_price"] for item in exact_listings
                            if item.get("current_price") is not None and item.get("availability") != "out_of_stock"
                        ]
                        if current_prices:
                            lowest = min(current_prices)
                            product["price"] = f"INR {lowest:,.2f}" if lowest % 1 else f"INR {lowest:,.0f}"
                        else:
                            # Never surface a historical editorial price as the current buying price.
                            product["price"] = None

                        active_listings = [item for item in exact_listings if item.get("availability") != "out_of_stock"]
                        has_unpriced_active_listing = any(item.get("current_price") is None for item in active_listings)
                        if budget and current_prices and min(current_prices) > budget["maximum"] and not has_unpriced_active_listing:
                            source_activities.append({
                                "message": f"Excluded {product.get('title')}: all verified in-stock marketplace prices exceed the {budget['currency']} {budget['maximum']:,.0f} budget.",
                            })
                            continue

                        for item in listings:
                            message = f"{item['marketplace']} exact listing found for {product.get('title')}: " if item.get("listing_url") else f"{item['marketplace']} has no matching product listing for {product.get('title')}: "
                            if item.get("listing_url"):
                                message += f"INR {item['current_price']:,.0f}" if item.get("current_price") is not None else "price unavailable"
                                if item.get("rating") is not None:
                                    message += f", rating {item['rating']}/{item.get('rating_scale') or 5}"
                                    if item.get("ratings_count"):
                                        message += f" from {item['ratings_count']:,} ratings"
                                message += f", availability {item['availability'].replace('_', ' ')}"
                            else:
                                message += item["availability"].replace("_", " ")
                            source_activities.append({
                                "message": message,
                                **({"source_url": item["listing_url"], "source_title": item.get("source_title") or item["marketplace"], "source_domain": _source_domain(item["listing_url"])} if item.get("listing_url") else {}),
                            })
                        marketplace_eligible_products.append(product)

                    products = marketplace_eligible_products
                    for product in products:
                        product["rank"] = None
                    if products:
                        rankable = []
                        family_versions: dict[str, list[tuple[int, ...]]] = {}
                        product_generations = {}
                        for product in products:
                            identity = _product_generation_identity(product.get("title", ""))
                            product_generations[id(product)] = identity
                            if identity:
                                family_versions.setdefault(identity[0], []).append(identity[1])
                        for product in products:
                            marketplace_ratings = product.get("marketplace_ratings") or []
                            primary_ratings = []
                            for item in marketplace_ratings:
                                try:
                                    rating_value = float(item.get("rating"))
                                    rating_scale = float(item.get("scale"))
                                    rating_reviews = int(item.get("review_count"))
                                except (AttributeError, TypeError, ValueError):
                                    continue
                                if (
                                    _is_primary_marketplace_domain(_source_domain(item.get("source_url") or ""))
                                    and rating_scale > 0
                                    and 0 < rating_value <= rating_scale
                                    and rating_reviews > 0
                                ):
                                    primary_ratings.append({**item, "rating": rating_value, "scale": rating_scale, "review_count": rating_reviews})
                            evidence_domains = {
                                _source_domain(source.get("url"))
                                for source in product.get("sources") or []
                                if source.get("url") and len(str(source.get("evidence") or "")) >= 100
                            }
                            cited_urls = {
                                str(source.get("url") or "").rstrip("/").casefold()
                                for source in product.get("sources") or [] if source.get("url")
                            }
                            cited_urls.update(
                                str(item.get("source_url") or "").rstrip("/").casefold()
                                for item in primary_ratings if item.get("source_url")
                            )
                            all_domains = evidence_domains | {
                                _source_domain(item.get("source_url") or "") for item in primary_ratings
                            }
                            if len(cited_urls) >= 3 and len(all_domains) >= 3:
                                citation_count = len(cited_urls)
                                total_reviews = sum(int(item["review_count"]) for item in primary_ratings)
                                combined_rating = (
                                    sum((item["rating"] / item["scale"]) * item["review_count"] for item in primary_ratings) / total_reviews
                                    if total_reviews > 0 else 0.0
                                )
                                has_marketplace_reviews = int(total_reviews > 0)
                                generation = product_generations.get(id(product))
                                newest_generation = int(bool(generation and generation[1] == max(family_versions.get(generation[0], [generation[1]]))))
                                product["_rank_metrics"] = (citation_count, has_marketplace_reviews, combined_rating, total_reviews, newest_generation, len(all_domains))
                                rankable.append(product)
                            else:
                                product["rank_reason"] = (
                                    f"Not ranked: found {len(cited_urls)} product citations across {len(all_domains)} domains; "
                                    "ranking needs at least 3 product-specific citations across 3 distinct domains."
                                )
                        rankable.sort(key=lambda product: product["_rank_metrics"], reverse=True)
                        for rank, product in enumerate(rankable, start=1):
                            product["rank"] = rank
                            citation_count, has_marketplace_reviews, combined_rating, total_reviews, _, domain_count = product["_rank_metrics"]
                            marketplace_summary = "; ".join(
                                f"{_source_domain(item.get('source_url') or '')} {item['rating']}/{item['scale']} ({int(item['review_count']):,} reviews)"
                                for item in product.get("marketplace_ratings") or []
                                if _is_primary_marketplace_domain(_source_domain(item.get("source_url") or ""))
                            )
                            review_summary = (
                                f"combined marketplace rating {combined_rating * 5:.2f}/5 from {total_reviews:,} reviews"
                                if has_marketplace_reviews else "no verified Amazon.in or Flipkart review data; ranked below equally cited products with reviews"
                            )
                            product["rank_reason"] = f"{citation_count} product-specific citations across {domain_count} domains | {review_summary} | {marketplace_summary or 'ranked by citations'}"
                            product.pop("_rank_metrics", None)
                        rankable_ids = {id(product) for product in rankable}
                        products.sort(key=lambda product: (0, product["rank"]) if id(product) in rankable_ids else (1, float("inf")))
                    if budget:
                        priced = sum(bool(product.get("price")) for product in products)
                        unpriced = len(products) - priced
                        note = f"Found {priced} product(s) with verified marketplace prices and kept {unpriced} exact listings with unavailable prices; known prices above the {budget['currency']} {budget['maximum']:,.0f} limit were excluded."
                    else:
                        note = f"Found {len(products)} source-supported product(s) matching the request."
                    if not products:
                        note = "No discovered product had a verifiable exact Amazon.in or Flipkart listing."
                    return {"product_schema": products, "_activities": [{"message": note}, *source_activities]}

                print(f"Attempt {attempt} produced no verifiable matching products; retrying...")
            except Exception as e:
                logger.exception("Attempt %d failed during product schema extraction", attempt)

            if attempt < max_retries:
                time.sleep(wait_time)

        if budget:
            note = f"No source-stated prices could be verified within the {budget['currency']} {budget['maximum']:,.0f} limit from {last_candidate_count} candidate(s)."
        else:
            note = "No products with sufficient source details could be extracted."
        return {"product_schema": [], "_activities": [{"message": note}]}

    return schema_mapping_node


def product_comparison_node_factory(llm):
    def product_comparison_node(state: State) -> Dict[str, Any]:
        product_schema = state.get("product_schema") or []
        if not product_schema:
            print("No matching products are available to compare.")
            return {"comparison": [], "best_product": {}}

        # Keep the comparison call small. Extraction can return long page text,
        # but the comparison only needs the product identity and key evidence.
        max_products = max(2, int(os.getenv("COMPARISON_MAX_PRODUCTS", "8")))
        max_text = max(500, int(os.getenv("COMPARISON_MAX_TEXT_CHARS", "1200")))
        comparison_data = []
        for product in product_schema[:max_products]:
            comparison_data.append({
                "title": product.get("title", ""),
                "content": (product.get("content") or "")[:max_text],
                "price": product.get("price"),
                "pros": (product.get("pros") or [])[:5],
                "cons": (product.get("cons") or [])[:5],
                "highlights": product.get("highlights") or {},
                "score": product.get("score"),
                "score_scale": product.get("score_scale"),
                "rating_source_domain": _source_domain(product.get("score_source_url") or ""),
                "review_count": product.get("review_count"),
                "marketplace_ratings": product.get("marketplace_ratings") or [],
                "where_to_buy": product.get("where_to_buy") or [],
                "rank": product.get("rank"),
                "citation_count": len(product.get("sources") or []),
                "source_domains": sorted({_source_domain(source.get("url")) for source in product.get("sources") or [] if source.get("url")}),
                "independent_domains": sorted({_source_domain(source.get("url")) for source in product.get("sources") or [] if source.get("url") and not _is_marketplace_domain(_source_domain(source.get("url")))}),
                "source_evidence": [
                    {"domain": _source_domain(source.get("url")), "url": source.get("url"), "evidence": (source.get("evidence") or "")[:420]}
                    for source in product.get("sources") or []
                    if source.get("url") and source.get("evidence")
                ],
            })

        prompt_template = """
You compare products for this exact request: {user_query}
Use only the supplied product and review evidence. Do not invent specifications, models, prices, popularity, or reliability claims.
Choose the best product that fits the request, not simply the cheapest one. Respect terms such as "balanced" by weighing the evidence across the product's main qualities. Use product-specific citation count across distinct domains as the primary ranking signal. When citation counts tie, prefer products with verified Amazon.in or Flipkart ratings and review counts over products with no marketplace review data. If both platforms have exact data, combine their normalized ratings weighted by each platform's stated review count and sum the review counts; preserve and report each platform's original values separately. After citation and marketplace review signals, use verified newer-generation evidence as a tie-break. Missing retailer ratings must not disqualify a product. Select rank 1 only if it meets the citation and category-evidence requirements; never select a product with fewer than three matching citations across three distinct domains as the top pick. Explain the pick using concrete supplied facts and, when available, include each sourced marketplace rating and review count separately. If citation evidence is insufficient, say so in the justification.
Prefer a newer, currently available generation over its superseded predecessor when sources verify that the newer model fits the user's budget. Do not treat a higher model number as proof by itself, and do not recommend an older generation simply because it has more scraped detail.
The best_product name must exactly match one of the supplied product titles.

First infer the requested product category from the user request and supplied products. Then choose 3-6 comparison attributes that matter most for this category and this request. The LLM must select these attributes from the evidence; do not use a fixed, universal attribute list or assume the products are phones. Use the same attribute names for every product so the options can be compared fairly. Use only source-supported values; write "Not available" for a selected attribute when a product's evidence does not state it. Do not invent specifications or include attributes irrelevant to the inferred product category.
For ratings, provide only an overall rating when an exact source rating on a 1-5 scale is stated; otherwise return null. Do not infer ratings from specifications and never use 0 as a missing-value placeholder. Keep reviews_summary and best-product justification
to at most two sentences each. Return one comparison for each supplied product.

Products:
{product_data}

Return ONLY valid JSON matching:
{format_instructions}
"""

        parser = JsonOutputParser(pydantic_object=ProductComparison)
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["product_data", "user_query"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        # Do not bind max_output_tokens at invocation time: the installed
        # langchain-google-genai 1.0.10 adapter only supports it at construction
        # and otherwise forwards it to the low-level client as an unknown kwarg.
        chain = prompt | llm | parser
        response = chain.invoke({"product_data": json.dumps(comparison_data, ensure_ascii=False), "user_query": state.get("query", "")})
        # Keep the comparison list aligned with every sourced shortlist product.
        # The model can occasionally omit a candidate despite being asked for one
        # comparison per product; fill only those missing rows, without inventing
        # numeric ratings or changing ratings it returned.
        def normalize_title(value: Any) -> str:
            return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())

        model_comparisons = response.get("comparisons", []) or []
        comparison_attributes = next(
            (list((item.get("specs_comparison") or {}).keys()) for item in model_comparisons if item.get("specs_comparison")),
            [],
        )
        if not comparison_attributes and comparison_data:
            comparison_attributes = list((comparison_data[0].get("highlights") or {}).keys())

        def aligned_attributes(item: dict, product: dict) -> dict:
            supplied = item.get("specs_comparison") or {}
            source_highlights = product.get("highlights") or {}
            supplied_by_key = {normalize_title(key): value for key, value in supplied.items()}
            source_by_key = {normalize_title(key): value for key, value in source_highlights.items()}
            attributes = {}
            for key in comparison_attributes:
                value = supplied_by_key.get(normalize_title(key))
                if value is None or value == "":
                    value = source_by_key.get(normalize_title(key))
                attributes[key] = value if value is not None and value != "" else "Not available"
            return attributes

        reconciled_comparisons = []
        used_comparisons = set()
        for product in comparison_data:
            product_title = product.get("title", "")
            product_key = normalize_title(product_title)
            match_index = next((
                index for index, item in enumerate(model_comparisons)
                if index not in used_comparisons
                and normalize_title(item.get("product_name")) == product_key
            ), None)
            if match_index is not None:
                used_comparisons.add(match_index)
                comparison = model_comparisons[match_index]
                comparison["specs_comparison"] = aligned_attributes(comparison, product)
                reconciled_comparisons.append(comparison)
                continue
            reconciled_comparisons.append({
                "product_name": product_title,
                "specs_comparison": aligned_attributes({}, product),
                "ratings_comparison": {"overall_rating": None},
                "reviews_summary": product.get("content") or "No additional review details were available for this product.",
            })

        best_product = response.get("best_product", {}) or {}
        rank_one = next((product for product in comparison_data if product.get("rank") == 1), None)
        candidate_names = {str(product.get("title", "")).strip().casefold() for product in comparison_data}
        selected_name = str(best_product.get("product_name", "")).strip().casefold()
        if selected_name not in candidate_names:
            logger.warning("Comparison model selected a product outside the sourced shortlist; clearing the pick.")
            best_product = {}
        elif best_product and rank_one and selected_name != str(rank_one.get("title", "")).strip().casefold():
            rank_one_comparison = next((item for item in reconciled_comparisons if str(item.get("product_name", "")).strip().casefold() == str(rank_one.get("title", "")).strip().casefold()), {})
            details = (rank_one_comparison.get("specs_comparison") or {})
            detail_text = "; ".join(f"{key.replace('_', ' ')}: {value}" for key, value in list(details.items())[:2] if value and str(value).casefold() != "not available")
            marketplace_summary = "; ".join(
                f"{_source_domain(item.get('source_url') or '')} {item.get('rating')}/{item.get('scale')} ({item.get('review_count')} reviews)"
                for item in rank_one.get("marketplace_ratings") or []
            )
            marketplace_summary = marketplace_summary or "no sourced Amazon.in or Flipkart rating was available, so the citation count determined its rank"
            best_product = {
                "product_name": rank_one.get("title", ""),
                "justification": (
                    f"Ranked #1 by {rank_one.get('citation_count', 0)} product-specific citations across {len(rank_one.get('source_domains') or [])} domains, then the review-count-weighted Amazon.in and Flipkart ratings: "
                    f"{marketplace_summary}. {detail_text}"
                ).strip(),
            }
            selected_name = str(best_product["product_name"]).strip().casefold()
        if best_product:
            selected_product = next((product for product in comparison_data if str(product.get("title", "")).strip().casefold() == selected_name), None)
            selected_comparison = next((item for item in reconciled_comparisons if str(item.get("product_name", "")).strip().casefold() == selected_name), None)
            evidence_domains = {
                source.get("domain")
                for source in (selected_product or {}).get("source_evidence") or []
                if source.get("domain") and len(str(source.get("evidence") or "")) >= 100
            }
            rating_domains = {
                _source_domain(item.get("source_url") or "")
                for item in (selected_product or {}).get("marketplace_ratings") or []
                if _is_primary_marketplace_domain(_source_domain(item.get("source_url") or ""))
            }
            all_evidence_domains = evidence_domains | rating_domains
            cited_urls = {
                str(source.get("url") or "").rstrip("/").casefold()
                for source in (selected_product or {}).get("source_evidence") or [] if source.get("domain")
            }
            cited_urls.update(
                str(item.get("source_url") or "").rstrip("/").casefold()
                for item in (selected_product or {}).get("marketplace_ratings") or [] if item.get("source_url")
            )
            comparison_attributes = (selected_comparison or {}).get("specs_comparison") or {}
            supported_attributes = [
                value for value in comparison_attributes.values()
                if value and str(value).strip().casefold() not in {"not available", "unknown", "n/a"}
            ]
            justification = str(best_product.get("justification") or "").strip()
            review_summary = str((selected_comparison or {}).get("reviews_summary") or "").strip()
            insufficient_language = any(term in justification.casefold() for term in ("insufficient evidence", "not enough evidence", "cannot confidently", "unable to verify"))
            useful_summary = len(review_summary) >= 30 and review_summary.casefold() not in {"not available", "no additional review details were available for this product."}
            if (
                not selected_product
                or selected_product.get("rank") != 1
                or len(all_evidence_domains) < 3
                or len(cited_urls) < 3
                or len(supported_attributes) < 2
                or len(justification) < 45
                or insufficient_language
                or (not useful_summary and len(supported_attributes) < 3)
            ):
                logger.warning(
                    "Clearing top pick because evidence is insufficient: candidates=%d, citations=%d, distinct_domains=%d, supported_attributes=%d.",
                    len(comparison_data), len(cited_urls), len(all_evidence_domains), len(supported_attributes),
                )
                best_product = {}

        return {
            "comparison": reconciled_comparisons,
            "best_product": best_product,
            **({"_activities": [{"message": "No top pick: a winner needs at least three product-matching citations across three distinct domains. Marketplace ratings break ranking ties when available."}]} if not best_product else {}),
        }

    return product_comparison_node


def youtube_review_node_factory(youtube_client):
    def youtube_review_node(state: State) -> Dict[str, Any]:
        best_product_name = (state.get("best_product") or {}).get("product_name")
        if not best_product_name or youtube_client is None:
            return {"youtube_link": None}

        try:
            search_response = (
                youtube_client.search()
                .list(
                    q=f"{best_product_name} review",
                    part="snippet",
                    type="video",
                    maxResults=1,
                )
                .execute()
            )
            items = search_response.get("items") or []
            if not items:
                return {"youtube_link": None}
            video_id = items[0]["id"]["videoId"]
            return {"youtube_link": f"https://www.youtube.com/watch?v={video_id}"}
        except Exception as e:
            print(f"Error during YouTube search: {e}")
            return {"youtube_link": None}

    return youtube_review_node


def display_node(state: State) -> Dict[str, Any]:
    return {
        "products": state.get("product_schema", []),
        "best_product": state.get("best_product", {}),
        "comparison": state.get("comparison", []),
        "youtube_link": state.get("youtube_link"),
    }


def send_email_node_factory(llm):
    def send_email_node(state: State) -> Dict[str, Any]:
        recipient_email = state.get("email") or ""
        best_product = state.get("best_product") or {}
        if not recipient_email or not best_product:
            # LangGraph requires each node to emit at least one state update.
            return {"email": recipient_email}

        best_product_name = best_product.get("product_name", "")
        justification = best_product.get("justification", "")
        youtube_link = state.get("youtube_link")

        parser = JsonOutputParser(pydantic_object=EmailRecommendation)
        prompt = PromptTemplate(
            template=EMAIL_TEMPLATE_PROMPT,
            input_variables=["product_name", "justification_line", "user_query"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        chain = prompt | llm | parser
        response = chain.invoke(
            {
                "product_name": best_product_name,
                "justification_line": justification,
                "user_query": state.get("query", ""),
            }
        )

        youtube_section = ""
        if youtube_link:
            youtube_section = (
                f'<p><a href="{youtube_link}">Watch the review on YouTube</a></p>'
            )

        html_content = EMAIL_HTML_TEMPLATE.format(
            heading=response["heading"],
            product_name=best_product_name,
            justification=response["justification_line"],
            youtube_section=youtube_section,
        )

        try:
            send_email(recipient_email, subject=response["subject"], body_html=html_content)
            print(f"Email sent successfully to {recipient_email}.")
        except Exception as e:
            print(f"Failed to send email: {e}")

        return {"email": recipient_email}

    return send_email_node


