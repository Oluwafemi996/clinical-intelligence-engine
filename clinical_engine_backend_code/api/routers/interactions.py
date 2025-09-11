from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select, or_, and_
from sqlalchemy.orm import Session
from typing import Iterable

from api.deps import get_db
from api.schemas import InteractionOut, InteractionListOut, InteractionCheckIn
from app.models import DrugInteraction

router = APIRouter(prefix="/interactions", tags=["Interactions"])

@router.get("/{drug_name}", response_model=InteractionListOut)
def interactions_for_drug(
    drug_name: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
):
    name = drug_name.lower()
    base = select(DrugInteraction).where(
        or_(
            func.lower(DrugInteraction.drug_a) == name,
            func.lower(DrugInteraction.drug_b) == name,
        )
    )

    total = db.scalar(select(func.count()).select_from(base.subquery()))
    items = db.execute(
        base.order_by(DrugInteraction.id).offset(offset).limit(limit)
    ).scalars().all()

    return {"total": total or 0, "items": items}

@router.post("/check", response_model=InteractionListOut)
def check_pairs(
    payload: InteractionCheckIn,
    db: Session = Depends(get_db),
):
    """
    Given a set of drug names, return all known interactions among them.
    """
    names = sorted({n.strip().lower() for n in payload.drugs if n and n.strip()})
    if not names:
        return {"total": 0, "items": []}

    # query where (drug_a in names AND drug_b in names)
    base = select(DrugInteraction).where(
        and_(
            func.lower(DrugInteraction.drug_a).in_(names),
            func.lower(DrugInteraction.drug_b).in_(names),
        )
    )
    total = db.scalar(select(func.count()).select_from(base.subquery()))
    items = db.execute(base.order_by(DrugInteraction.id)).scalars().all()
    return {"total": total or 0, "items": items}
