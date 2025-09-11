from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, Integer, String, DateTime
from datetime import datetime

Base = declarative_base()

# ✅ DRUG TABLE
class Drug(Base):
    __tablename__ = "drugs"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False, index=True)
    description = Column(String)
    side_effects = Column(String)
    substitutes = Column(String)
    chemical_class = Column(String)
    habit_forming = Column(String)
    therapeutic_class = Column(String)
    action_class = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

# ✅ DRUG INTERACTION TABLE
class DrugInteraction(Base):
    __tablename__ = "drug_interactions"

    id = Column(Integer, primary_key=True, index=True)
    drug_a = Column(String, nullable=False, index=True)
    drug_b = Column(String, nullable=False, index=True)
    interaction_description = Column(String)

__all__ = ["Drug", "DrugInteraction", "Base"]
