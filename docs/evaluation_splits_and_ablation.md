# Train / Validation / Test, Baselines, and Ablation

Easy reference for how AMARS is trained, scored, and compared.  
(Related: [`george_feedback_simple.md`](george_feedback_simple.md), [`george_bpr_gate.md`](george_bpr_gate.md), [`george_ndcg_gate.md`](george_ndcg_gate.md), [`george_point2.md`](george_point2.md))

---

## The main pipeline

```text
TRAIN  →  build CF, CB, Temporal
              ↓
VAL    →  teach the gate  (MSE labels  OR  BPR pairs  OR  NDCG@K labels)
              ↓
TEST   →  report NDCG  (paper / thesis tables)

Ablation (separate):  Full AMARS  vs  “remove one part”
Baselines (same test):  CF / CB / 0.5/0.5 / tuned mix  (no gate)
```

---

## What each split is for

For each user, ratings are ordered by time and split roughly **80% / 10% / 10%**.

| Split | Role | School analogy |
|---|---|---|
| **Train** | Fit CF, CB, Temporal; build each user’s gate features (rating count, average, etc.) | Lessons and homework |
| **Validation** | Teach the gate; also pick the best fixed CF/CB mix for the tuned baseline | Practice test |
| **Test** | Final metrics for the paper (Precision / Recall / NDCG@10, coverage, CIs) | Real exam |

The exam is never used to teach the gate.

---

## Three ways to teach the gate (same VAL → TEST flow)

Only **Full AMARS** uses the gate. Switching the gate does not change CF-only, CB-only, or fixed blends.

| Gate | How it learns on validation | Flag | Results folder | Doc |
|---|---|---|---|---|
| **MSE (original)** | Label = which of CF / CB / Temporal has lowest star-rating error | `AMARS_GATE=mse` (default) | `outputs/` (unchanged) | paper / this file |
| **BPR** | Liked validation item above a random unseen item | `AMARS_GATE=bpr` | `outputs/george_bpr/` | [`george_bpr_gate.md`](george_bpr_gate.md) |
| **NDCG@K** | Label = which of CF / CB / Temporal has highest NDCG@K on validation (MSE fallback if all-zero / tie) | `AMARS_GATE=ndcg` | `outputs/george_ndcg/` | [`george_ndcg_gate.md`](george_ndcg_gate.md) |

All three still report **test** NDCG. Validation is only for teaching the gate.

```bash
# Original (default)
AMARS_GATE=mse python -m evaluation.thesis_baselines

# NDCG@10 labels (closer to how the paper grades)
AMARS_FAST=1 AMARS_GATE=ndcg python -m evaluation.thesis_baselines

# Amazon
AMARS_FAST=1 AMARS_GATE=ndcg python -m amazon_eval.run_amars
```

---

## Baselines (same test, no gate)

These sit next to Full AMARS in the thesis / paper tables. They have **no gate**, so BPR does not apply to them.

| Baseline | What it does |
|---|---|
| CF only | Collaborative scores alone |
| CB only | Content scores alone |
| 0.5/0.5 CF+CB | Fixed equal blend for every user |
| Validation-tuned CF+CB | One global mix chosen on validation (e.g. MovieLens w_cf = 0.60) |

Fair comparison for George’s Point 1:

- Same baselines on test  
- Full AMARS with MSE gate vs Full AMARS with BPR gate  

---

## Ablation (separate experiment)

**Ablation** = start from Full AMARS and remove one piece at a time; the drop shows how much that piece mattered.

```text
Full AMARS
   vs  without Temporal   (or similar “remove one part” rows)
   vs  without Trending
   vs  CF-only / CB-only style checks
```

| Question | Experiment |
|---|---|
| Do we need Temporal / Trending / …? | **Ablation** (`main.py` → Table 3 style results) |
| Should the gate be trained on ranking instead of star error? | **BPR and/or NDCG labels vs MSE** (`AMARS_GATE=bpr` or `ndcg`) |

You do **not** need to rerun the ablation study just to answer the ranking-gate question.

---

## Where results are written

| Run | Typical outputs |
|---|---|
| Original MovieLens thesis eval | `outputs/thesis_*.csv`, `outputs/thesis_evaluation_report.md` |
| MovieLens BPR / NDCG gates | `outputs/george_bpr/`, `outputs/george_ndcg/` |
| Amazon original / BPR / NDCG | `.../amars/`, `.../amars_george_bpr/`, `.../amars_george_ndcg/` |
| Ablation | `outputs/ablation_results.csv` (from ablation / notebook path) |

---

## One-sentence summary

**Train** builds the recommenders → **validation** teaches the gate (MSE or BPR) → **test** is the score that counts; **baselines** are fixed systems without a gate; **ablation** asks what happens if you remove one part of Full AMARS.
