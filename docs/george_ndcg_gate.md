# Ranking-label Fusion Gate (NDCG@K)

Optional gate for George’s Point 1 (“train for ranking / top‑K, not star error”),  
closer to the paper’s metric than BPR’s liked-vs-random pairs.

Related:

- Plain-language feedback: [`docs/george_feedback_simple.md`](george_feedback_simple.md)
- Train / val / test overview: [`docs/evaluation_splits_and_ablation.md`](evaluation_splits_and_ablation.md)
- BPR gate (pairwise ranking): [`docs/george_bpr_gate.md`](george_bpr_gate.md)

**Nothing was removed.** Default `AMARS_GATE=mse` is the original paper gate.

---

## 1. Why this exists

George asked to train the gate on **ranking quality**, not on who guesses stars best (MSE).

| Approach | What it optimises | Match to NDCG@10 exam? |
|---|---|---|
| **MSE** (paper default) | Lowest star error on validation | Weak |
| **BPR** (`AMARS_GATE=bpr`) | Liked item above a **random** unseen item | Partial (pairwise, easy negatives) |
| **NDCG** (`AMARS_GATE=ndcg`) | Which of CF / CB / Temporal has best **NDCG@K** on validation | Stronger (same metric family as the paper) |

BPR is ranking training, but not the same game as top‑10. The NDCG gate uses the same **logistic** meta-learner as MSE; only the **labels** change.

---

## 2. How the NDCG gate works

1. Fit CF, CB, Temporal on **train** (frozen afterward).  
2. Build the usual 7 user features from **train** history.  
3. For each user with liked validation items (rating ≥ 4):
   - Rank the catalogue with CF alone, CB alone, Temporal alone (exclude that user’s **train** items).  
   - Compute **NDCG@K** (K=10) against liked validation items.  
   - **Label** = the component with the unique highest NDCG (and NDCG > 0).  
4. **Fallback:** if all three NDCG are 0, or there is a tie for the best, use the **original MSE label** for that user.  
   (Without this, `argmax([0,0,0])` always picks CF and poisons the gate — see §5.)  
5. Train multinomial logistic regression: features → label (same as MSE).  
6. At test time: same inference as the paper (softmax, trending prior, Temporal cap, CF/CB floors, `FUSION_BLEND_MODE`).

### No data leakage

- Recommenders: **train**  
- Gate labels: **validation**  
- Reported metrics: **test**

---

## 3. How to run it

| Variable | Values | Meaning |
|---|---|---|
| `AMARS_GATE` | `mse` (default) / `bpr` / `ndcg` | Which gate training mode |
| `AMARS_FAST` | `0` (default) / `1` | Faster per-user row lookup (results unchanged) |

```bash
cd /Users/deepakjhanji/Downloads/AMARS
source .venv/bin/activate

# Amazon (try first)
AMARS_FAST=1 AMARS_GATE=ndcg python -m amazon_eval.run_amars

# MovieLens 20M (long run — keep Mac awake)
caffeinate -i env AMARS_FAST=1 AMARS_GATE=ndcg python -m evaluation.thesis_baselines \
  2>&1 | tee outputs/george_ndcg_movielens.log
```

Log must show:

```text
Fusion gate: ndcg (labels = best validation NDCG@K)
Fast user lookup (AMARS_FAST): on
```

Also look for:

```text
NDCG@10 labels: CF=…  CB=…  Temporal=… | unique NDCG winners=…  MSE fallback (ties/all-zero)=…
```

---

## 4. Where results are saved

| Run | Folder |
|---|---|
| MovieLens NDCG gate | `outputs/george_ndcg/` |
| Amazon NDCG gate | `outputs/amazon_videogames/amars_george_ndcg/` |
| Original MSE (unchanged) | `outputs/`, `outputs/amazon_videogames/amars/` |
| BPR | `outputs/george_bpr/`, `.../amars_george_bpr/` |

Files in each folder: `thesis_results_with_ci.csv`, `thesis_segmentation.csv`, `thesis_fusion_coefficients.csv`, `thesis_evaluation_report.md`.

---

## 5. Amazon results (recorded)

### Label teaching signal (important)

After the MSE-fallback fix:

```text
unique NDCG winners=849  MSE fallback (ties/all-zero)=36,726
CF=19,064  CB=1,918  Temporal=16,593
```

So on Amazon ~**98%** of users with liked validation items still get an **MSE** label; only ~**2%** get a true NDCG winner. The NDCG gate is therefore mostly the MSE gate on this sparse dataset.

**First buggy run (do not use):** all-zero NDCG → `argmax` → fake CF labels (`CF=36,726`), Full AMARS NDCG@10 = **0.0039**, then crashed exporting binary sklearn coefficients. Fixed in code; that 0.0039 number is invalid.

### Test NDCG@10 (fixed run)

| System | NDCG@10 |
|---|---|
| CF only | 0.0004 |
| CB only | 0.0087 |
| 0.5/0.5 | 0.0078 |
| Val-tuned (w_cf=0.05) | **0.0097** |
| Full AMARS (**NDCG gate**) | **0.0058** |
| Full AMARS (MSE, earlier) | 0.0064 |
| Full AMARS (BPR, earlier) | 0.0095 |

**Conclusion on Amazon:** NDCG labels did not beat MSE (0.0058 ≈ 0.0064, slightly lower) and still trail the tuned blend. Sparse validation makes top‑10 labels rare; BPR helped Amazon mainly by pushing toward CB, not by rich per-user NDCG supervision.

---

## 6. MovieLens results (recorded)

```text
unique NDCG winners=18,381  MSE fallback (ties/all-zero)=108,990
CF=78,791  CB=14,294  Temporal=34,286
Meta-learner training accuracy: 0.649
```

About **14%** of users with usable val history get a true NDCG winner (vs ~2% on Amazon); **~86%** still use MSE fallback.

### Test NDCG@10

| System | NDCG@10 |
|---|---|
| CF only | 0.0156 |
| CB only | 0.0140 |
| 0.5/0.5 | 0.0448 |
| Val-tuned (w_cf=0.60) | **0.0456** |
| Full AMARS (**NDCG gate**) | **0.0437** [0.0431, 0.0443] |
| Full AMARS (MSE, paper) | **0.0438** [0.0432, 0.0444] |
| Full AMARS (BPR) | **0.0291** |

### Segmentation (NDCG gate)

| Segment | NDCG AMARS | W_CF | W_CB |
|---|---|---|---|
| sparse (5–20) | 0.0536 | 0.43 | 0.25 |
| medium (21–100) | 0.0361 | 0.44 | 0.25 |
| dense (>100) | 0.0530 | 0.49 | 0.24 |

CF weight still rises with history (0.43 → 0.49), same story as the MSE gate (0.39 → 0.49 in the paper).

**Conclusion on MovieLens:** NDCG labels ≈ MSE gate (0.0437 vs 0.0438). Still trails the tuned blend (0.0456). Much better than BPR (0.0291). Most users still fall back to MSE labels, so the gate barely moves.

---

## 7. Files changed

| File | Role |
|---|---|
| `agents/ndcg_gate.py` | **New.** Validation NDCG@K labels + MSE fallback + logistic fit |
| `agents/fusion_agent.py` | Branch: if `FUSION_GATE == "ndcg"` call `fit_ndcg_gate`; MSE/BPR unchanged |
| `config.py` | `AMARS_GATE=ndcg` allowed; `GATE_RUN_NAME=george_ndcg` |
| `evaluation/fusion_coef_export.py` | **New.** Safe coefficient CSV for binary or 3-class sklearn |
| `evaluation/thesis_baselines.py`, `amazon_eval/run_amars.py`, `evaluation/thesis_report.py` | Logging + coef export |
| This doc + `evaluation_splits_and_ablation.md` | Documentation |

---

## 8. How to read results (checklist)

- Only **Full AMARS** changes across `mse` / `bpr` / `ndcg`. CF / CB / 0.5/0.5 / tuned blend stay the same.  
- “Training accuracy” for NDCG/MSE is classifier accuracy on labels — **not** comparable to BPR pair accuracy.  
- On sparse data, high `MSE fallback` means the run is largely an MSE gate; say so in any write-up to George.  
- Coefficient export supports 2-class sklearn models (binary `coef_` shape).

---

## One-sentence summary

`AMARS_GATE=ndcg` keeps the paper’s logistic gate but labels users by who wins validation **NDCG@10**, with MSE fallback when top‑K is uninformative; default MSE and BPR paths are untouched.
