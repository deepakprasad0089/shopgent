"""External service clients and LangGraph node implementations."""
from __future__ import annotations
import json, logging, os, smtplib, time
import requests
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault("USER_AGENT", "ShoppingAgent/1.0")
from googleapiclient.discovery import build
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient
from .schemas import EmailRecommendation, ListOfProductReviews, ProductComparison, State

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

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
                "temperature": float(os.getenv("OPENROUTER_TEMPERATURE", "0.5")),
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
        temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.5")),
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
            return {"blogs_content": []}

        try:
            max_results = int(os.getenv("TAVILY_MAX_RESULTS", "3"))
            response = tavily_client.search(
                query=query,
                max_results=max_results,
                include_raw_content="markdown",
            )
            results = response.get("results") or []
            if not results:
                return {"blogs_content": []}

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
                if not content:
                    content = blog.get("content") or ""
                    if content:
                        print(f"Using Tavily search snippet for {blog_url} after page extraction failed.")
                if not content:
                    continue
                blogs_content.append(
                    {
                        "title": blog.get("title", ""),
                        "url": blog_url,
                        "content": content,
                        "score": blog.get("score", 0.0),
                    }
                )

            return {"blogs_content": blogs_content}
        except Exception as e:
            print(f"Error with Tavily search: {e}")
            return {"blogs_content": []}

    return tavily_search_node


def schema_mapping_node_factory(llm):
    def schema_mapping_node(state: State) -> Dict[str, Any]:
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

        prompt_template = """
You are a professional assistant tasked with extracting structured product information from blog content.

### Instructions:
For each product mentioned, populate the `products` array with:
- title
- url
- content (concise summary)
- pros (if available; else infer from content)
- cons (if available; else infer from content)
- highlights (key specs/features; if available; else infer)
- score (numeric rating if present; else 0.0)

### Blogs Content:
{blogs_content}

Return ONLY valid JSON matching:
{format_instructions}
"""

        parser = JsonOutputParser(pydantic_object=ListOfProductReviews)
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["blogs_content"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        for attempt in range(1, max_retries + 1):
            try:
                chain = prompt | llm | parser
                response = chain.invoke({"blogs_content": blogs_content})
                products = response.get("products") or []
                if len(products) >= 2:
                    return {"product_schema": products}

                print(f"Attempt {attempt} produced <2 products; retrying...")
            except Exception as e:
                print(f"Attempt {attempt} failed during schema extraction: {e}")

            if attempt < max_retries:
                time.sleep(wait_time)

        return {"product_schema": []}

    return schema_mapping_node


def product_comparison_node_factory(llm):
    def product_comparison_node(state: State) -> Dict[str, Any]:
        product_schema = state.get("product_schema") or []
        if len(product_schema) < 2:
            print("Not enough products to compare; skipping comparison.")
            return {"comparison": [], "best_product": {}}

        # Keep the comparison call small. Extraction can return long page text,
        # but the comparison only needs the product identity and key evidence.
        max_products = max(2, int(os.getenv("COMPARISON_MAX_PRODUCTS", "4")))
        max_text = max(500, int(os.getenv("COMPARISON_MAX_TEXT_CHARS", "1200")))
        comparison_data = []
        for product in product_schema[:max_products]:
            comparison_data.append({
                "title": product.get("title", ""),
                "content": (product.get("content") or "")[:max_text],
                "pros": (product.get("pros") or [])[:5],
                "cons": (product.get("cons") or [])[:5],
                "highlights": product.get("highlights") or {},
                "score": product.get("score", 0),
            })

        prompt_template = """
You compare products using only the supplied evidence. Do not invent specifications.

For each product, provide concise values (one short phrase per spec/rating field).
If a specification is missing, say "Not available". Ratings should be 1-5 and
reflect only supplied evidence. Keep reviews_summary and best-product justification
to at most two sentences each. Return one comparison for each supplied product.

Products:
{product_data}

Return ONLY valid JSON matching:
{format_instructions}
"""

        parser = JsonOutputParser(pydantic_object=ProductComparison)
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["product_data"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        # Do not bind max_output_tokens at invocation time: the installed
        # langchain-google-genai 1.0.10 adapter only supports it at construction
        # and otherwise forwards it to the low-level client as an unknown kwarg.
        chain = prompt | llm | parser
        response = chain.invoke({"product_data": json.dumps(comparison_data, ensure_ascii=False)})

        return {
            "comparison": response.get("comparisons", []),
            "best_product": response.get("best_product", {}),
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


