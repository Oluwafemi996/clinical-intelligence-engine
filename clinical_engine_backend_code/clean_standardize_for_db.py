import argparse
import re
import pandas as pd
from pathlib import Path

# -------- helpers --------

DOSAGE_RE = re.compile(
    r"""(?ix)
    \b\d+(\.\d+)?\s*(mg|g|mcg|μg|ug|ml|l|iu|units|%|meq)\b |
    \b\d+(\.\d+)?\s*(/|\-)\s*\d+(\.\d+)?\s*(mg|g|mcg|ml|%)\b |
    \bcr|xr|sr|ir|odt|er|mr|dr|ec\b
    """
)

PARENS_RE = re.compile(r"\s*\([^)]*\)")
SPACES_RE = re.compile(r"\s+")

def norm(s: str | None) -> str | None:
    """normalize a drug string to a canonical key"""
    if s is None:
        return None
    s = str(s).strip().lower()
    if not s or s == "nan":
        return None
    s = PARENS_RE.sub("", s)
    s = DOSAGE_RE.sub(" ", s)
    s = re.sub(r"[^a-z0-9\s\-/]", " ", s)  # keep letters, digits, spaces, dash, slash
    s = SPACES_RE.sub(" ", s).strip(" -/")
    return s or None

def shortlist(*candidates):
    """first non-empty string from a list"""
    for c in candidates:
        c = None if pd.isna(c) else str(c).strip()
        if c:
            return c
    return None

def truncate(val: str | None, limit: int = 500) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val)
    return s[:limit]

# -------- main cleaning --------

def build_brand_map(df: pd.DataFrame) -> dict[str, str]:
    """
    Build alias map brand->generic/canonical using both *_drug2 and *_drug1 columns.
    Preference order for canonical: normalized_name > generic_name_* > drug_name_*
    """
    brand_cols = ["brand_names_drug2", "brand_names_drug1"]
    generic_cols = [
        ("normalized_name", None),
        ("generic_name_drug2", "drug_name_drug2"),
        ("generic_name_drug1", "drug_name_drug1"),
    ]

    alias = {}

    for _, row in df.iterrows():
        # find canonical for this row
        canon_raw = None
        for best, fallback in generic_cols:
            canon_raw = shortlist(row.get(best), row.get(fallback) if fallback else None)
            if canon_raw:
                break
        canon = norm(canon_raw)
        if not canon:
            continue

        # map each brand token to this canonical
        for bcol in brand_cols:
            brands = row.get(bcol)
            if not isinstance(brands, str) or not brands.strip():
                continue
            # brand list may be comma-separated
            for brand in [x.strip() for x in brands.split(",") if x.strip()]:
                brand_key = norm(brand)
                if brand_key and brand_key != canon:
                    # first come, first served (keeps mapping stable)
                    alias.setdefault(brand_key, canon)

        # also map the row's own non-canonical names to canon
        for name_col in ["drug_name_drug2", "drug_name_drug1", "generic_name_drug2", "generic_name_drug1"]:
            raw = row.get(name_col)
            key = norm(raw)
            if key and key != canon:
                alias.setdefault(key, canon)

    return alias

def canonicalize(name: str | None, alias_map: dict[str, str]) -> str | None:
    key = norm(name)
    if not key:
        return None
    return alias_map.get(key, key)

def clean_drugs(drugs_csv: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    df = pd.read_csv(drugs_csv)

    # Build brand/generic alias map first (needs raw data)
    alias_map = build_brand_map(df)

    # choose a canonical name for each row
    names = []
    for _, row in df.iterrows():
        raw_name = shortlist(
            row.get("normalized_name"),
            row.get("generic_name_drug2"),
            row.get("generic_name_drug1"),
            row.get("drug_name_drug2"),
            row.get("drug_name_drug1"),
        )
        names.append(canonicalize(raw_name, alias_map))
    df["__canon_name"] = names

    # prepare model columns
    out = pd.DataFrame({
        "name": df["__canon_name"],
        "description": df.get("medical_condition_description_drug2", pd.Series([None]*len(df))),
        "side_effects": df.get("side_effects_drug2", pd.Series([None]*len(df))),
        "substitutes": df.get("related_drugs_drug2", pd.Series([None]*len(df))),
        "chemical_class": df.get("drug_classes_drug2", pd.Series([None]*len(df))),
        "habit_forming": df.get("csa_drug2", pd.Series([None]*len(df))),  # controlled substance category
        "therapeutic_class": df.get("activity_drug2", pd.Series([None]*len(df))),
        "action_class": df.get("rx_otc_drug2", pd.Series([None]*len(df))), # Rx/OTC marker as proxy
    })

    # fallback for missing: try *_drug1 columns
    if out["description"].isna().all() and "medical_condition_description_drug1" in df.columns:
        out["description"] = df["medical_condition_description_drug1"]

    if out["side_effects"].isna().all() and "side_effects_drug1" in df.columns:
        out["side_effects"] = df["side_effects_drug1"]

    if out["substitutes"].isna().all() and "related_drugs_drug1" in df.columns:
        out["substitutes"] = df["related_drugs_drug1"]

    if out["chemical_class"].isna().all() and "drug_classes_drug1" in df.columns:
        out["chemical_class"] = df["drug_classes_drug1"]

    if out["therapeutic_class"].isna().all() and "activity_drug1" in df.columns:
        out["therapeutic_class"] = df["activity_drug1"]

    if out["action_class"].isna().all() and "rx_otc_drug1" in df.columns:
        out["action_class"] = df["rx_otc_drug1"]

    # truncate long text to be safe with DB column sizes
    for col in ["description", "side_effects", "substitutes",
                "chemical_class", "habit_forming", "therapeutic_class", "action_class"]:
        out[col] = out[col].apply(lambda x: truncate(x, 500))

    # drop rows without a usable name
    before = len(out)
    out = out[out["name"].notna() & (out["name"].str.len() > 0)]
    out = out.drop_duplicates(subset=["name"])
    after = len(out)

    print(f"🧼 drugs: kept {after}/{before} unique canonical names")

    return out, alias_map

def clean_interactions(interactions_csv: Path, alias_map: dict[str, str], drug_name_set: set[str]) -> pd.DataFrame:
    df = pd.read_csv(interactions_csv)

    # normalize/alias both sides
    df["drug_a"] = df["drug_a"].apply(lambda x: canonicalize(x, alias_map))
    df["drug_b"] = df["drug_b"].apply(lambda x: canonicalize(x, alias_map))

    # standardize description column name -> interaction_description
    desc_col = None
    for c in ["interaction_description", "description", "details", "note"]:
        if c in df.columns:
            desc_col = c
            break
    if desc_col is None:
        df["interaction_description"] = None
    else:
        df["interaction_description"] = df[desc_col].apply(lambda x: truncate(x, 1000))

    # keep only needed columns
    out = df[["drug_a", "drug_b", "interaction_description"]].copy()

    # filter unusable rows
    before = len(out)
    out = out[out["drug_a"].notna() & out["drug_b"].notna()]

    # (optional) keep only interactions where both drugs exist in our drugs table set
    both_present = out["drug_a"].isin(drug_name_set) & out["drug_b"].isin(drug_name_set)
    matched = int(both_present.sum())
    out_matched = out[both_present].copy()

    print(f"🧩 interactions: {matched}/{before} rows where both drugs exist in drugs table set")

    return out_matched

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drugs_csv", required=True, help="path to drugs_ready.csv")
    ap.add_argument("--interactions_csv", required=True, help="path to drug_interactions_ready.csv")
    ap.add_argument("--out_drugs", default="drugs_clean_for_db.csv")
    ap.add_argument("--out_interactions", default="drug_interactions_clean_for_db.csv")
    args = ap.parse_args()

    drugs_csv = Path(args.drugs_csv)
    interactions_csv = Path(args.interactions_csv)

    drugs_df, alias_map = clean_drugs(drugs_csv)
    drug_name_set = set(drugs_df["name"].tolist())

    inter_df = clean_interactions(interactions_csv, alias_map, drug_name_set)

    # Save
    drugs_df.to_csv(args.out_drugs, index=False)
    inter_df.to_csv(args.out_interactions, index=False)

    # Coverage stats for your dissertation
    print("\n—— SUMMARY ——")
    print(f"📝 drugs written -> {args.out_drugs} ({len(drugs_df)} rows)")
    print(f"🔗 interactions written -> {args.out_interactions} ({len(inter_df)} rows)")

    # show top 10 unmatched (for reporting) – compute from original interactions normalized
    raw_inter = pd.read_csv(interactions_csv)
    raw_inter["drug_a_norm"] = raw_inter["drug_a"].apply(lambda x: canonicalize(x, alias_map))
    raw_inter["drug_b_norm"] = raw_inter["drug_b"].apply(lambda x: canonicalize(x, alias_map))
    unmatched = raw_inter[
        (~raw_inter["drug_a_norm"].isin(drug_name_set)) |
        (~raw_inter["drug_b_norm"].isin(drug_name_set))
    ]
    u_a = set(unmatched["drug_a_norm"].dropna().unique())
    u_b = set(unmatched["drug_b_norm"].dropna().unique())
    sample_unmatched = sorted((u_a | u_b))[:10]
    print(f"❗ sample unmatched canonical names (first 10): {sample_unmatched}")

if __name__ == "__main__":
    main()
