from app.database import engine
from app.models import Base  # existing Drug, DrugInteraction
from app.models_nlp import NLPRequest, NLPEntity  # new NLP models

try:
    Base.metadata.create_all(bind=engine)
    print("✅ Tables created successfully.")
except Exception as e:
    print(f"❌ Error creating tables: {e}")
