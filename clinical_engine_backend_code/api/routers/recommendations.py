# api/routers/recommendations.py
from typing import List, Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException

from services.recommendation_service import recommend, artifacts_status

router = APIRouter(prefix="/recommendations", tags=["Recommendations"])

class SuggestRequest(BaseModel):
    text: str = Field(..., description="Free-text: symptoms, condition, notes, etc.")
    current_drugs: Optional[List[str]] = Field(default=[], description="Drugs the patient is currently on")
    top_k: int = Field(default=10, ge=1, le=50)

class SuggestResponse(BaseModel):
    query: str
    avoided: List[str]
    results: List[dict]
    meta: dict

@router.get("/status")
def status():
    """Quick check that model artifacts are present."""
    st = artifacts_status()
    if not (st["has_vocab"] and st["has_docs"]):
        raise HTTPException(status_code=503, detail={"message": "Artifacts missing. Run training script.", **st})
    return st

@router.post("/suggest", response_model=SuggestResponse)
def suggest(payload: SuggestRequest):
    st = artifacts_status()
    if not (st["has_vocab"] and st["has_docs"]):
        raise HTTPException(status_code=503, detail={"message": "Artifacts missing. Run training script.", **st})

    res = recommend(payload.text, payload.current_drugs or [], top_k=payload.top_k)
    return SuggestResponse(
        query=payload.text,
        avoided=[(d or "").lower().strip() for d in (payload.current_drugs or [])],
        results=res,
        meta={"source": "tfidf-lite", **st.get("meta", {})}
    )
