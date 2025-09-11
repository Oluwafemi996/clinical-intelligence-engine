# -*- coding: utf-8 -*-
# Train a binary classifier to predict if (drug_a, drug_b) has an interaction.
# Outputs:
#   artifacts/interaction_clf.joblib
#   artifacts/confusion_matrix.png
#   artifacts/model_report.json

import json
import random
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib

# ---- DB imports (use your existing app DB config & models) ----
from app.database import engine, SessionLocal
from app.models import Drug

ART = Path(__file__).resolve().parents[1] / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

RNG = 42
random.seed(RNG)
np.random.seed(RNG)

def build_drug_text_profile(d: pd.Series) -> str:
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

def fetch_tables():
    session = SessionLocal()
    try:
        # Pull all drugs to a DataFrame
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

    # Pull all interactions (drug_a, drug_b)
    with engine.begin() as conn:
        di = pd.read_sql(text("""
            SELECT LOWER(drug_a) AS drug_a, LOWER(drug_b) AS drug_b
            FROM drug_interactions
        """), conn)

    return df_drugs, di

def build_dataset(df_drugs: pd.DataFrame, di: pd.DataFrame, max_neg_per_pos=1):
    # Canonical set of drug names we have text for
    df_drugs["profile"] = df_drugs.apply(build_drug_text_profile, axis=1)
    name_to_profile = dict(zip(df_drugs["name"].str.lower(), df_drugs["profile"]))

    # Keep only interactions where both drugs have profiles
    di = di[(di["drug_a"].isin(name_to_profile)) & (di["drug_b"].isin(name_to_profile))]
    di = di[di["drug_a"] != di["drug_b"]].drop_duplicates()

    pos_pairs = list(di.itertuples(index=False, name=None))  # [(a,b), ...]
    n_pos = len(pos_pairs)

    # Build a set for quick membership test
    pos_set = set(pos_pairs)

    # Sample negatives by random pairing of distinct drugs
    names = list(name_to_profile.keys())
    N = len(names)
    neg_pairs = set()
    target_negs = n_pos * max_neg_per_pos

    while len(neg_pairs) < target_negs and len(neg_pairs) < 200000:  # safety cap
        a, b = random.sample(names, 2)
        pair = (a, b)
        if pair in pos_set:
            continue
        if pair in neg_pairs:
            continue
        neg_pairs.add(pair)

    neg_pairs = list(neg_pairs)
    print(f"Positives: {n_pos}   Negatives: {len(neg_pairs)}")

    # Build texts and labels
    X_text = []
    y = []
    def pair_text(a, b):
        return name_to_profile[a] + " [SEP] " + name_to_profile[b]

    for a, b in pos_pairs:
        X_text.append(pair_text(a, b))
        y.append(1)
    for a, b in neg_pairs:
        X_text.append(pair_text(a, b))
        y.append(0)

    return X_text, np.array(y)

def plot_confusion_matrix(cm, labels, outpath):
    fig = plt.figure(figsize=(4.5, 4.0))
    plt.imshow(cm, interpolation='nearest')
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    fig.savefig(outpath, dpi=180, bbox_inches="tight")
    plt.close(fig)

def main():
    df_drugs, di = fetch_tables()
    if df_drugs.empty or di.empty:
        raise RuntimeError("Empty drugs or interactions table; ensure ingestion is complete.")

    X_text, y = build_dataset(df_drugs, di, max_neg_per_pos=1)

    # Vectorize
    vec = TfidfVectorizer(min_df=3, ngram_range=(1,2), max_features=50000)
    X = vec.fit_transform(X_text)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RNG, stratify=y)

    # Train baseline classifier
    clf = LogisticRegression(max_iter=200, n_jobs=None)
    clf.fit(X_tr, y_tr)

    # Evaluate
    y_pred = clf.predict(X_te)
    report = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, y_pred)

    # Save artifacts
    joblib.dump({"vectorizer": vec, "model": clf}, ART / "interaction_clf.joblib")

    # Plot confusion matrix
    plot_confusion_matrix(cm, labels=["No-Interaction", "Interaction"], outpath=ART / "confusion_matrix.png")

    # Save JSON report
    meta = {
        "built_at": datetime.utcnow().isoformat() + "Z",
        "n_samples": int(len(y)),
        "class_balance": {"negatives": int((y==0).sum()), "positives": int((y==1).sum())},
    }
    with open(ART / "model_report.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "classification_report": report}, f, indent=2)

    print("✅ Trained interaction classifier")
    print(f"   Confusion matrix saved -> {ART / 'confusion_matrix.png'}")
    print(f"   Model report saved     -> {ART / 'model_report.json'}")
    print(f"   Model artifact         -> {ART / 'interaction_clf.joblib'}")

if __name__ == "__main__":
    main()
