import pandas as pd
from sqlalchemy.exc import IntegrityError
from app.database import SessionLocal
from app.models import DrugInteraction

# Point to your cleaned interactions file
INTERACTIONS_FILE = "drug_interactions_clean_for_db.csv"

session = SessionLocal()

try:
    df = pd.read_csv(INTERACTIONS_FILE)
    print(f"📦 Loaded {len(df)} drug interactions from {INTERACTIONS_FILE}")

    # Convert DataFrame rows to list of dicts for SQLAlchemy
    interactions_data = df.to_dict(orient="records")

    session.bulk_insert_mappings(DrugInteraction, interactions_data)
    session.commit()

    print(f"\n✅ Successfully inserted {len(interactions_data)} drug interactions.")

except IntegrityError as e:
    session.rollback()
    print(f"⚠️ Integrity error: {e}")
except Exception as e:
    session.rollback()
    print(f"❌ Error: {e}")
finally:
    session.close()