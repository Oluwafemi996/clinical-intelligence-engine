# clinical_engine_backend_code/services/nlp_service.py
from __future__ import annotations
import re
import time
from typing import Dict, List, Optional, Set

import spacy
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import Drug

# ---------------------------
# Normalization helpers
# ---------------------------

DOSAGE_RE = re.compile(
    r"""(?ix)
    \b\d+(\.\d+)?\s*(mg|g|mcg|μg|ug|ml|l|iu|units|%|meq)\b |
    \b\d+(\.\d+)?\s*(/|\-)\s*\d+(\.\d+)?\s*(mg|g|mcg|ml|%)\b |
    \bcr|xr|sr|ir|odt|er|mr|dr|ec\b
    """
)
PARENS_RE = re.compile(r"\s*\([^)]*\)")
SPACES_RE = re.compile(r"\s+")

def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = PARENS_RE.sub("", s)
    s = DOSAGE_RE.sub(" ", s)
    s = re.sub(r"[^a-z0-9\s\-/]", " ", s)
    s = SPACES_RE.sub(" ", s).strip(" -/")
    return s

# ---------------------------
# Load NLP model (lightweight)
# ---------------------------

try:
    nlp = spacy.blank("en")
except Exception:  # very defensive; model is simple
    nlp = None

# ---------------------------
# Drug dictionary cache (from DB)
# ---------------------------

_DRUG_CACHE: Optional[Set[str]] = None
_CACHE_EXPIRES_AT: float = 0.0
_CACHE_TTL_SECONDS: int = 600  # 10 minutes

def _now() -> float:
    return time.time()

def load_drug_dict_from_db() -> Set[str]:
    """
    Pull canonical drug names from PostgreSQL (drugs.name), normalize,
    and return as a set for fast membership tests.
    """
    names: Set[str] = set()
    with SessionLocal() as session:  # type: Session
        stmt = select(Drug.name)
        for (name,) in session.execute(stmt):
            if name:
                names.add(normalize_text(str(name)))
    return names

def get_drug_dict_cached() -> Set[str]:
    global _DRUG_CACHE, _CACHE_EXPIRES_AT
    if _DRUG_CACHE is None or _now() >= _CACHE_EXPIRES_AT:
        _DRUG_CACHE = load_drug_dict_from_db()
        _CACHE_EXPIRES_AT = _now() + _CACHE_TTL_SECONDS
    return _DRUG_CACHE

def refresh_drug_cache() -> Dict[str, int | bool]:
    """
    Force-refresh the cache and return a small meta payload.
    """
    global _DRUG_CACHE, _CACHE_EXPIRES_AT
    _DRUG_CACHE = load_drug_dict_from_db()
    _CACHE_EXPIRES_AT = _now() + _CACHE_TTL_SECONDS
    return {
        "size": len(_DRUG_CACHE),
        "ttl_seconds": _CACHE_TTL_SECONDS,
        "refreshed": True,
    }

def cache_meta() -> Dict[str, int | bool]:
    """
    Introspection helper the router can return to clients.
    """
    remaining = max(0, int(_CACHE_EXPIRES_AT - _now()))
    return {
        "drug_dict_size": 0 if _DRUG_CACHE is None else len(_DRUG_CACHE),
        "cache_ttl_seconds": _CACHE_TTL_SECONDS,
        "seconds_until_expiry": remaining,
        "refreshed": _DRUG_CACHE is not None and remaining > 0,
    }

# ---------------------------
# Detection
# ---------------------------

SYMPTOM_LEXICON = {
    "fever", "headache", "nausea", "vomiting", "diarrhea", "fatigue",
    "dizziness", "cough", "rash", "pain", "insomnia",
    "hypertension", "hypotension", "tachycardia"
}

def detect_drugs(text_norm: str, drug_dict: Set[str]) -> List[str]:
    """
    Very simple detector:
    - split on whitespace and punctuation
    - check tokens and slash/dash compounds (e.g., 'alogliptin-metformin' -> both)
    - return unique hits in input order
    """
    hits: List[str] = []
    seen: Set[str] = set()

    # token scan
    tokens = re.split(r"[^a-z0-9\/\-]+", text_norm)
    for tok in tokens:
        if not tok:
            continue

        # handle compounds like a/b or a-b
        parts = re.split(r"[\/\-]", tok)
        for p in parts:
            if not p:
                continue
            if p in drug_dict and p not in seen:
                hits.append(p)
                seen.add(p)

    return hits

def detect_symptoms(text_norm: str) -> List[str]:
    hits = []
    for s in SYMPTOM_LEXICON:
        if re.search(rf"\b{s}\b", text_norm):
            hits.append(s)
    return hits

# ---------------------------
# Public pipeline
# ---------------------------

def nlp_pipeline(text: str) -> Dict:
    """
    Normalize text, detect drug/symptom mentions using the live DB-derived dictionary,
    and return a structured payload compatible with your API responses.
    """
    text = text or ""
    normalized = normalize_text(text)

    drug_dict = get_drug_dict_cached()
    drugs = detect_drugs(normalized, drug_dict)
    symptoms = detect_symptoms(normalized)

    return {
        "text": text,
        "normalized_text": normalized,
        "drugs_detected": drugs,
        "symptoms_detected": symptoms,
        "counts": {"drugs": len(drugs), "symptoms": len(symptoms)},
        "meta": cache_meta(),
    }
