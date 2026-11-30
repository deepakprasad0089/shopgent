"""HTTP API and server-sent progress updates."""
import json
import logging
import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from .marketplaces import lookup_product_marketplaces
from .nodes import _traced_tavily_search, build_tavily
from .workflow import iter_staged

logger = logging.getLogger(__name__)
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
IS_PRODUCTION = APP_ENV == "production"
CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]

app = FastAPI(
    title="Shopgent API",
    version="1.0.0",
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
    openapi_url=None if IS_PRODUCTION else "/openapi.json",
)
if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

class RecommendationRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    email: Optional[str] = Field(None, max_length=320)

class MarketplaceRefreshRequest(BaseModel):
    title: str = Field(min_length=2, max_length=500)
    highlights: dict = Field(default_factory=dict)

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.get("/api/health/ready")
def readiness():
    missing = []
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("OPENROUTER_API_KEY")):
        missing.append("GOOGLE_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY")
    if missing:
        raise HTTPException(status_code=503, detail={"status": "not_ready", "missing": missing})
    return {"status": "ready"}

@app.post("/api/recommend")
def recommend(payload: RecommendationRequest):
    def events():
        try:
            for event in iter_staged(payload.query, payload.email):
                yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
        except Exception as exc:
            logger.exception("Recommendation request failed")
            message = "The research request failed. Please try again shortly." if IS_PRODUCTION else str(exc)
            yield f"data: {json.dumps({'type': 'error', 'message': message}, ensure_ascii=False)}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    })

@app.post("/api/marketplaces/refresh")
def refresh_marketplaces(payload: MarketplaceRefreshRequest):
    try:
        listings = lookup_product_marketplaces(
            build_tavily(),
            {"title": payload.title, "highlights": payload.highlights},
            _traced_tavily_search,
        )
        return {"where_to_buy": listings}
    except Exception as exc:
        logger.exception("Marketplace refresh failed")
        raise HTTPException(status_code=503, detail="Marketplace search is temporarily unavailable.") from exc
