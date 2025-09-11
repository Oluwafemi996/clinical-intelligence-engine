# Compare a few simple models and plot a metric bar chart.
# Outputs: artifacts/model_comparison.png

from pathlib import Path
import random
import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import matplotlib.pyplot as plt

from app.database import engine, SessionLocal
from app.models import Drug

ART = Path(__file__).resolve().parents[1] / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

RNG = 42
random.seed(RNG)
np.random.seed(RNG)

def fetch_data():
    session = SessionLocal()
    try:
        drugs = session.query(Drug).all()
        rows = []
        for r in drugs:
            rows.append({
                "name": r.name,
                "description": r.description,
                "side_effects": r.side_effects,
                "therapeutic_class": r.therapeutic_class,
                "action_class": r.action_class,
                "chemical_class": r.chemical_class,
                "substitutes": r.substitutes,
                "habit_forming": r.habit_forming,
            })
        df_drugs = pd.DataFrame(rows).dropna(subset=["name"]).drop_duplicates(subset=["name"])
    finally:
        session.close()

    with engine.begin() as conn:
        di = pd.read_sql(text("""
            SELECT LOWER(drug_a) AS drug_a, LOWER(drug_b) AS drug_b
            FROM drug_interactions
        """), conn)

    return df_drugs, di

def profile(d: pd.Series) -> str:
    parts = [
        d.get("name") or "",
        d.get("description") or "",
        d.get("side_effects") or "",
        d.get("therapeutic_class") or "",
        d.get("action_class") or "",
        d.get("chemical_class") or "",
        d.get("substitutes") or "",
        d.get("habit_forming") or "",
    ]
    return " ".join([p for p in parts if isinstance(p, str)]).lower()

def build_dataset(df_drugs, di, kneg=1):
    df_drugs["txt"] = df_drugs.apply(profile, axis=1)
    name2txt = dict(zip(df_drugs["name"].str.lower(), df_drugs["txt"]))
    di = di[(di["drug_a"].isin(name2txt)) & (di["drug_b"].isin(name2txt))]
    di = di[di["drug_a"] != di["drug_b"]].drop_duplicates()

    pos = list(di.itertuples(index=False, name=None))
    names = list(name2txt.keys())

    pos_set = set(pos)
    neg = set()
    target = len(pos) * kneg
    while len(neg) < target and len(neg) < 200000:
        a, b = random.sample(names, 2)
        if (a,b) not in pos_set:
            neg.add((a,b))
    neg = list(neg)

    def pt(a,b): return name2txt[a] + " [SEP] " + name2txt[b]

    X_text = [pt(a,b) for a,b in pos] + [pt(a,b) for a,b in neg]
    y = np.array([1]*len(pos) + [0]*len(neg))

    return X_text, y

def main():
    df_drugs, di = fetch_data()
    X_text, y = build_dataset(df_drugs, di, kneg=1)

    vec = TfidfVectorizer(min_df=3, ngram_range=(1,2), max_features=50000)
    X = vec.fit_transform(X_text)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RNG, stratify=y)

    models = {
        "LogReg": LogisticRegression(max_iter=200),
        "LinearSVC": LinearSVC(),
        "MultinomialNB": MultinomialNB(),
    }

    results = []
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        p = precision_score(y_te, y_pred, zero_division=0)
        r = recall_score(y_te, y_pred, zero_division=0)
        f1 = f1_score(y_te, y_pred, zero_division=0)
        results.append((name, acc, p, r, f1))

    # Plot
    labels = [r[0] for r in results]
    f1s = [r[4] for r in results]

    fig = plt.figure(figsize=(5.5, 3.5))
    plt.bar(labels, f1s)
    plt.title("Model Comparison (F1 score)")
    plt.ylabel("F1")
    plt.xlabel("Model")
    plt.tight_layout()
    fig.savefig(ART / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("✅ Saved model comparison ->", ART / "model_comparison.png")

if __name__ == "__main__":
    main()
