from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func, select
from api.schemas import DrugOut, DrugListOut
from api.deps import get_db
from app.models import Drug

router = APIRouter(prefix="/drugs", tags=["Drugs"])

@router.get("", response_model=DrugListOut)
def list_drugs(
    q: str | None = Query(default=None, description="Search by name (case-insensitive)"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
):
    stmt = select(Drug)
    if q:
        stmt = stmt.where(func.lower(Drug.name).like(f"%{q.lower()}%"))

    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    items = db.execute(stmt.order_by(Drug.name).offset(offset).limit(limit)).scalars().all()
    return {"total": total or 0, "items": items}

@router.get("/{name}", response_model=DrugOut)
def get_drug(
    name: str,
    db: Session = Depends(get_db),
):
    item = db.execute(
        select(Drug).where(func.lower(Drug.name) == name.lower())
    ).scalar_one_or_none()
    if not item:
        raise HTTPException(status_code=404, detail="Drug not found")
    return item
