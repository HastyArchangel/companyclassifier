import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm.auto import tqdm
import torch
import os

# export AMD_SERIALIZE_KERNEL=3
# export TORCH_USE_HIP_DSA=1

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"

TOP_K = 5

THRESHOLD_HIGH = 0.72
THRESHOLD_MED  = 0.65
THRESHOLD_LOW  = 0.55

SHOW_CONFIDENCE = True

CACHE_COMPANY_FILE = "company_emb.npy"
CACHE_LABEL_FILE   = "label_emb.npy"

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16

print(f"\n--- HARDWARE ---")
print(f"Device: {DEVICE.upper()}")
print(f"Model:  {EMBEDDING_MODEL}\n")


# --- HELPERS ---
def safe_str(x):
    return str(x) if pd.notna(x) else ""

def build_company_text(row):
    niche    = safe_str(row.get("niche", "")).strip()
    category = safe_str(row.get("category", "")).strip()
    sector   = safe_str(row.get("sector", "")).strip()
    desc     = safe_str(row.get("description", "")).strip()

    classification = " > ".join(filter(None, [sector, category, niche]))
    first_sentence = desc.split(".")[:2] if desc else []

    parts = []
    if classification:
        parts.append(f"Business type: {classification}.")
    if first_sentence:
        parts.append(f"Activity: {first_sentence}.")

    return " ".join(parts)

def format_labels(preds, show_confidence):
    if show_confidence:
        return "; ".join(f"{label} ({score:.3f})" for label, score in preds)
    else:
        return "; ".join(label for label, _ in preds)


# --- LOAD DATA ---
company_df   = pd.read_csv("company_data.csv").fillna("")
insurance_df = pd.read_csv("insurance_taxonomy.csv").fillna("")

company_df["unified_text"] = company_df.apply(build_company_text, axis=1)

INSTRUCTION   = "Instruct: Given a company description, retrieve the most relevant business industry category\nQuery: "
company_texts = [INSTRUCTION + t for t in company_df["unified_text"].tolist()]
label_texts   = insurance_df["label"].tolist()  # Qwen3: no instruction on document side


# --- EMBEDDINGS ---
model = None

if os.path.exists(CACHE_COMPANY_FILE):
    print("Loading cached company embeddings...")
    company_emb = np.load(CACHE_COMPANY_FILE)
else:
    print("Computing company embeddings...")
    model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
    company_emb = model.encode(
        company_texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=BATCH_SIZE,
    )
    np.save(CACHE_COMPANY_FILE, company_emb)

if os.path.exists(CACHE_LABEL_FILE):
    print("Loading cached label embeddings...")
    label_emb = np.load(CACHE_LABEL_FILE)
else:
    print("Computing label embeddings...")
    if model is None:
        model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
    label_emb = model.encode(
        label_texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=BATCH_SIZE,
    )
    np.save(CACHE_LABEL_FILE, label_emb)


# --- MATCHING ---
rows = []
for i in tqdm(range(len(company_df)), desc="Matching companies"):
    sims  = cosine_similarity(company_emb[i].reshape(1, -1), label_emb).flatten()
    order = np.argsort(-sims)[:TOP_K]

    row = {"company_idx": i}
    for rank_pos, label_idx in enumerate(order, start=1):
        row[f"top{rank_pos}_label"] = insurance_df.at[label_idx, "label"]
        row[f"top{rank_pos}_score"] = float(sims[label_idx])

    rows.append(row)

matches_df = pd.DataFrame(rows)


# --- LABEL DECISION ---
def decide_labels(row):
    chosen = []

    for r in range(1, TOP_K + 1):
        sc    = row.get(f"top{r}_score", 0.0)
        label = row.get(f"top{r}_label", "")

        if sc >= THRESHOLD_HIGH:
            chosen.append((label, sc))

        elif sc >= THRESHOLD_MED:
            top1_sc = row.get("top1_score", 0.0)
            if (top1_sc - sc) <= 0.03:
                chosen.append((label, sc))

        elif sc >= THRESHOLD_LOW:
            if r == 1:
                top2_sc = row.get("top2_score", 0.0)
                if (sc - top2_sc) >= 0.05:
                    chosen.append((label, sc))

    if not chosen:
        chosen.append((row["top1_label"], row.get("top1_score", 0.0)))

    return chosen


matches_df["predicted_labels"] = matches_df.apply(decide_labels, axis=1)

# --- OUTPUT ---
output_df = pd.DataFrame({
    "unified_text":    company_df["unified_text"],
    "insurance_label": matches_df["predicted_labels"].apply(
        lambda preds: format_labels(preds, SHOW_CONFIDENCE)
    ),
})

N = len(output_df)
print(f"\nPredictions for {N}/{N} companies (100.0%)")

all_top1 = matches_df["top1_score"].tolist()
print(f"Top-1 score — mean: {np.mean(all_top1):.3f}  min: {np.min(all_top1):.3f}  max: {np.max(all_top1):.3f}")

os.makedirs("output", exist_ok=True)
output_df.to_csv("output/company_with_predictions.csv", index=False)
print("Saved -> output/company_with_predictions.csv")