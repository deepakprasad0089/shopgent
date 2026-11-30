"""HTTP API and server-sent progress updates."""
import json
import logging
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from .workflow import iter_staged

logger = logging.getLogger(__name__)

app = FastAPI(title="Shopgent API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["GET", "POST"], allow_headers=["*"])

class RecommendationRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    email: Optional[str] = None

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.post("/api/recommend")
def recommend(payload: RecommendationRequest):
    def events():
        try:
            for event in iter_staged(payload.query, payload.email):
                yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
        except Exception as exc:
            logger.exception("Recommendation request failed: query=%r", payload.query)
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
