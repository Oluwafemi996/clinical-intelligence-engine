from pydantic import BaseModel, ConfigDict
from typing import Optional, List

# Pydantic v2 style (works great with FastAPI 0.111+)
class DrugOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    description: Optional[str] = None
    side_effects: Optional[str] = None
    substitutes: Optional[str] = None
    chemical_class: Optional[str] = None
    habit_forming: Optional[str] = None
    therapeutic_class: Optional[str] = None
    action_class: Optional[str] = None

class DrugListOut(BaseModel):
    total: int
    items: list[DrugOut]

class InteractionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    drug_a: str
    drug_b: str
    interaction_description: Optional[str] = None

class InteractionListOut(BaseModel):
    total: int
    items: list[InteractionOut]

class InteractionCheckIn(BaseModel):
    drugs: List[str]
