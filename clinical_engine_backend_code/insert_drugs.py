import pandas as pd
from sqlalchemy.exc import IntegrityError
from app.database import SessionLocal
from app.models import Drug

# Point to your cleaned drugs file
DRUGS_FILE = "drugs_clean_for_db.csv"

session = SessionLocal()

try:
    df = pd.read_csv(DRUGS_FILE)
    print(f"📦 Loaded {len(df)} drugs from {DRUGS_FILE}")

    # Convert DataFrame rows to list of dicts for SQLAlchemy
    drugs_data = df.to_dict(orient="records")

    session.bulk_insert_mappings(Drug, drugs_data)
    session.commit()

    print(f"\n✅ Successfully inserted {len(drugs_data)} drugs.")

except IntegrityError as e:
    session.rollback()
    print(f"⚠️ Integrity error: {e}")
except Exception as e:
    session.rollback()
    print(f"❌ Error: {e}")
finally:
    session.close()