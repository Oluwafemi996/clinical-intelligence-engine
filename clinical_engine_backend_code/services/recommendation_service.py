# services/recommendation_service.py
# Load artifacts, compute cosine similarity to user query, avoid interacting drugs.

import re
import pickle
import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from app.database import SessionLocal
from app.models import DrugInteraction

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
VOCAB_PKL = ARTIFACT_DIR / "vocab_idf.pkl"
DOCS_PKL  = ARTIFACT_DIR / "drugs_tfidf.pkl"
META_JSON = ARTIFACT_DIR / "model_meta.json"

TOKEN_RE = re.compile(r"[a-z]+")

def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower() if text else "")

@lru_cache(maxsize=1)
def _load_idf():
    with open(VOCAB_PKL, "rb") as f:
        return pickle.load(f)  # dict[str, float]

@lru_cache(maxsize=1)
def _load_docs():
    with open(DOCS_PKL, "rb") as f:
        return pickle.load(f)  # list[{"name": str, "weights": dict[str,float]}]

def _vectorize_query(text: str) -> dict[str, float]:
    idf = _load_idf()
    toks = tokenize(text)
    from collections import Counter
    tf = Counter(toks)
    weights = {}
    import math
    for term, f in tf.items():
        if term in idf:
            w = (1 + math.log(1 + f)) * idf[term]
            weights[term] = w
    # L2 normalize
    norm = math.sqrt(sum(v*v for v in weights.values())) or 1.0
    return {t: v/norm for t, v in weights.items()}

def _cosine_sparse(a: dict[str,float], b: dict[str,float]) -> float:
    # dot over term intersection
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(va * b.get(t, 0.0) for t, va in a.items())

def _interaction_blocklist(current: Iterable[str]) -> set[str]:
    """
    Given a set/list of current drugs, return a set of drugs that interact with them
    (including the current drugs themselves), by querying drug_interactions.
    """
    cur = {c.lower().strip() for c in current if c}
    if not cur:
        return set()

    session = SessionLocal()
    try:
        q = (
            session.query(DrugInteraction.drug_a, DrugInteraction.drug_b)
            .filter((DrugInteraction.drug_a.in_(cur)) | (DrugInteraction.drug_b.in_(cur)))
        )
        blocked = set(cur)  # also avoid re-suggesting the same drug
        for a, b in q:
            a = a.lower().strip() if a else ""
            b = b.lower().strip() if b else ""
            if a in cur and b:
                blocked.add(b)
            if b in cur and a:
                blocked.add(a)
        return blocked
    finally:
        session.close()

def recommend(query_text: str, avoid: Iterable[str] = (), top_k: int = 10) -> list[dict]:
    """
    Score all drugs against the free-text query (symptoms, condition, notes),
    then filter out any that interact with current meds (avoid).
    """
    docs = _load_docs()
    qv = _vectorize_query(query_text)
    blocked = _interaction_blocklist(avoid)

    scored = []
    for row in docs:
        name = row["name"]
        score = _cosine_sparse(qv, row["weights"])
        if score <= 0.0:
            continue
        if name.lower().strip() in blocked:
            continue
        scored.append({"name": name, "score": round(float(score), 6)})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[: top_k]

def artifacts_status() -> dict:
    meta = {}
    if META_JSON.exists():
        meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    return {
        "artifacts_dir": str(ARTIFACT_DIR),
        "has_vocab": VOCAB_PKL.exists(),
        "has_docs": DOCS_PKL.exists(),
        "meta": meta,
    }
