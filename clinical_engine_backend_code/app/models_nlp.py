from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from .models import Base  # re-use your existing Base

class NLPRequest(Base):
    __tablename__ = "nlp_requests"
    id = Column(Integer, primary_key=True)
    raw_text = Column(Text, nullable=False)
    normalized_text = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

    entities = relationship("NLPEntity", back_populates="request", cascade="all, delete-orphan")

class NLPEntity(Base):
    __tablename__ = "nlp_entities"
    id = Column(Integer, primary_key=True)
    request_id = Column(Integer, ForeignKey("nlp_requests.id"), nullable=False)
    entity = Column(String, nullable=False)          # what NLP extracted (e.g., "ibuprofen")
    canonical = Column(String, nullable=True)        # post-normalization/alias match, if any
    kind = Column(String, nullable=True)             # "drug" | "symptom" | "other"
    created_at = Column(DateTime, default=datetime.utcnow)

    request = relationship("NLPRequest", back_populates="entities")
