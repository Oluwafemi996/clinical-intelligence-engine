# clinical_engine_backend_code/api/routers/nlp.py
from fastapi import APIRouter
from pydantic import BaseModel

from services.nlp_service import (
    nlp_pipeline,
    refresh_drug_cache,
    cache_meta,
)

router = APIRouter(prefix="/nlp", tags=["NLP"])

class NLPCheckIn(BaseModel):
    text: str

@router.post("/check", summary="Extract drugs/symptoms from text")
def nlp_check(payload: NLPCheckIn):
    return nlp_pipeline(payload.text)

@router.post("/refresh", summary="Refresh drug dictionary cache from DB")
def nlp_refresh(force: bool = False):
    return refresh_drug_cache(force=force)

@router.get("/cache_meta", summary="Get cache status")
def nlp_cache_meta():
    return cache_meta()
