import os
import pandas as pd
from rapidfuzz import process, fuzz
from tqdm import tqdm
import re
from concurrent.futures import ThreadPoolExecutor

# ==== FILE PATHS ====
DRUG_FILE_1 = "drugs_side_effects_drugs_com.csv"
DRUG_FILE_2 = "drugs_cleaned_dataset.csv"
INTERACTION_FOLDER = "data/interactions/"
OUTPUT_DRUGS = "drugs_ready.csv"
OUTPUT_INTERACTIONS = "drug_interactions_ready.csv"

# ==== NORMALIZATION ====
def normalize_name(name):
    """Cleans drug names for better matching"""
    if pd.isna(name):
        return ""
    name = name.lower()
    name = re.sub(r'\b(mg|ml|tablet|tab|capsule|syrup|injection|cream)\b', '', name)
    name = re.sub(r'[^a-z0-9\s]', '', name)
    return name.strip()

def get_block_key(name):
    return name[:3] if len(name) >= 3 else name

# ==== LOAD + MERGE DRUG DATASETS ====
print("📦 Loading and merging drug datasets...")

drug1 = pd.read_csv(DRUG_FILE_1)
drug2 = pd.read_csv(DRUG_FILE_2, sep='\t', on_bad_lines='skip')

drug1.columns = drug1.columns.str.strip().str.lower().str.replace(" ", "_")
drug2.columns = drug2.columns.str.strip().str.lower().str.replace(" ", "_")

drug1 = drug1.dropna(subset=["drug_name"])
drug2 = drug2.dropna(subset=["drug_name"])

drug1["normalized_name"] = drug1["drug_name"].apply(normalize_name)
drug2["normalized_name"] = drug2["drug_name"].apply(normalize_name)

drug_df = pd.merge(drug2, drug1, on="normalized_name", how="outer", suffixes=("_drug2", "_drug1"))
drug_df["block"] = drug_df["normalized_name"].apply(get_block_key)

drug_blocks = drug_df.groupby("block")["normalized_name"].unique().to_dict()

print(f"✅ Merged {len(drug_df)} drug records into {len(drug_blocks)} fuzzy blocks.")

# ==== LOAD + MERGE INTERACTION DATASETS ====
print("📦 Merging drug interaction datasets...")
all_interactions = []

for file in os.listdir(INTERACTION_FOLDER):
    if file.endswith(".csv"):
        path = os.path.join(INTERACTION_FOLDER, file)
        df = pd.read_csv(path, low_memory=False)

        seen = {}
        new_cols = []
        for col in df.columns:
            if col in seen:
                seen[col] += 1
                new_cols.append(f"{col}_{seen[col]}")
            else:
                seen[col] = 0
                new_cols.append(col)
        df.columns = new_cols

        drug_a_col = next((c for c in df.columns if "drug 1" in c.lower() or "drug a" in c.lower()), None)
        drug_b_col = next((c for c in df.columns if "drug 2" in c.lower() or "drug b" in c.lower()), None)
        desc_col = next((c for c in df.columns if "description" in c.lower()), df.columns[-1])

        df = df[[drug_a_col, drug_b_col, desc_col]].copy()
        df.columns = ["drug_a", "drug_b", "description"]
        df['drug_a'] = df['drug_a'].apply(normalize_name)
        df['drug_b'] = df['drug_b'].apply(normalize_name)
        df['description'] = df['description'].astype(str)

        all_interactions.append(df)

merged_df = pd.concat(all_interactions, ignore_index=True)
print(f"✅ Total interactions merged: {len(merged_df)}")

# ==== FUZZY MATCHING ====
def fuzzy_match_block(drug_name, drug_blocks):
    block = get_block_key(drug_name)
    candidates = drug_blocks.get(block)

    if candidates is None or len(candidates) == 0:
        return None

    # ✅ Force to list for safety
    if not isinstance(candidates, list):
        candidates = list(candidates)

    match, score, _ = process.extractOne(drug_name, candidates, scorer=fuzz.WRatio)
    return match if score >= 80 else None

def match_row(row):
    return {
        "drug_a": fuzzy_match_block(row['drug_a'], drug_blocks),
        "drug_b": fuzzy_match_block(row['drug_b'], drug_blocks),
        "description": row['description']
    }

# ==== MULTI-THREADING ====
max_threads = os.cpu_count()
print(f"🔎 Matching interactions using {max_threads} threads...")

results = []
with ThreadPoolExecutor(max_workers=max_threads) as executor:
    for res in tqdm(executor.map(match_row, merged_df.to_dict("records")), total=len(merged_df), desc="🔄 Matching progress"):
        if res["drug_a"] and res["drug_b"]:
            results.append(res)

linked_df = pd.DataFrame(results).drop_duplicates(subset=["drug_a", "drug_b"])
print(f"✅ Interactions matched and cleaned: {len(linked_df)}")

# ==== SAVE CLEANED FILES ====
drug_df.to_csv(OUTPUT_DRUGS, index=False)
linked_df.to_csv(OUTPUT_INTERACTIONS, index=False)

print("🎉 Cleaning and merging complete!")
print(f"📂 Drugs file saved as: {OUTPUT_DRUGS}")
print(f"📂 Interactions file saved as: {OUTPUT_INTERACTIONS}")
