# Company → Insurance Taxonomy Classifier

Zero-shot semantic retrieval pipeline that maps companies to one or more labels from a static 220-label insurance taxonomy.

## Approach

The problem is framed as **semantic retrieval**, not classification. No labeled training data exists, so instead of training a classifier, company descriptions and taxonomy labels are encoded into the same embedding space and matched by cosine similarity.

**Why not TF-IDF?** Keyword overlap fails on paraphrases, multilingual input, and domain jargon.  
**Why not zero-shot classifiers (BART-MNLI)?** They degrade badly at 220 labels.  
**Why embeddings?** Handles all of the above, scales linearly, requires no training data.

## Pipeline

```
Raw company data
    → text preparation (sector > category > niche + sentences from description)
    → Embedding model (bge-m3, QWEN-Embedding 4B)
    → cosine similarity against all 220 label embeddings
    → threshold-based multi-label decision
    → final output
```

## Text Preparation

| Source | Usage | Reason |
|---|---|---|
| `sector > category > niche` | ✅  | Most reliable |
| Description (first sentence) | ✅ Partially | Full description adds noise |
| `business_tags` | ❌ | Frequently misleading |

```python
def build_company_text(row):
    classification = " > ".join(filter(None, [sector, category, niche]))
    short_description = desc.split(".")[:2] if desc else []
    return f"Business type: {classification}. Activity: {first_sentence}."
```

## Model

**`BAAI/bge-m3`** 

The ideal model for this task would be `Qwen3-Embedding` (MTEB retrieval: 69.6, ~7.5GB VRAM) or the 8B variant (~14GB). Both were tested but encountered memory allocation errors on the available AMD/ROCm GPU. `bge-m3` was chosen as the best model that runs stably within the hardware constraints, with the added benefit of native multilingual support, relevant given the dataset contains companies from Japan, Poland, Argentina, Brazil, and other non-English areas.

Embeddings are cached to `.npy` files after the first run.

## Multi-label Decision Logic

Scores are cosine similarities in `[0, 1]`. Modern instruction-tuned models produce compressed distributions — scores above `0.72` are strong matches.

| Tier | Score | Condition | Action |
|---|---|---|---|
| HIGH | ≥ 0.72 | any rank | include unconditionally |
| MEDIUM | 0.65–0.72 | gap to top-1 ≤ 0.03 | include if competitive |
| LOW | 0.55–0.65 | rank=1 AND gap to top-2 ≥ 0.05 | include only if it stands out |
| FALLBACK | any | nothing selected | assign top-1 regardless |

Output format (with `SHOW_CONFIDENCE = True`):
```
Electric Line Construction (0.741); Pipeline Construction Services (0.718)
```

## Known Limitations

**No ground truth** - thresholds were calibrated by manual inspection of ~50 cases, not optimized against labeled data. 

**Taxonomy coverage gaps** - some companies have no good match in the 220 labels (e.g. a Japanese vegetable retailer, a Brazilian fintech). The fallback assigns the nearest available label, which may be wrong. These cases are identifiable by low top-1 scores (< 0.50).


## Scalability

The label set (220 vectors) is computed once, never changes. Only company embeddings grow with the dataset.
Caching embeddings improves scalability because we compute the expensive vector representations only once and reuse them in future runs. This eliminates repeated heavy model inference, significantly reducing processing time, GPU usage, and cost as the dataset grows.

## Setup

```bash
python -m venv venv
source venv/bin/activate

# Install PyTorch with correct CUDA version first
nvidia-smi | grep "CUDA Version"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Output is saved to `output/company_with_predictions.csv` with all original columns plus `insurance_label`.

To reset embeddings cache (required when switching models):
```bash
rm company_emb.npy label_emb.npy
```

## Configuration

All tuneable parameters are at the top of `main.py`:

```python
EMBEDDING_MODEL     = "Qwen/Qwen3-Embedding-4B"
TOP_K               = 5       
SHOW_CONFIDENCE     = True    
THRESHOLD_HIGH      = 0.72
THRESHOLD_MED       = 0.65
THRESHOLD_LOW       = 0.55
BATCH_SIZE          = 128     
```