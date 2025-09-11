from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class DrugSchema(BaseModel):
    name: str
    description: Optional[str]
    side_effects: Optional[str]
    substitutes: Optional[str]
    chemical_class: Optional[str]
    habit_forming: Optional[str]
    therapeutic_class: Optional[str]
    action_class: Optional[str]
    created_at: Optional[datetime]
    updated_at: Optional[datetime]

    class Config:
        orm_mode = True

class DrugInteractionSchema(BaseModel):
    drug_a: str
    drug_b: str
    interaction_description: Optional[str]

    class Config:
        orm_mode = True
