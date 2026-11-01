# George's Point 2 — Fixed same-signal baselines

Fair test of the **gate**: keep the same recommendation signals as Full AMARS,  
change only whether weights are learned per user or fixed for everyone.

Related: [`george_feedback_simple.md`](george_feedback_simple.md),  
[`evaluation_splits_and_ablation.md`](evaluation_splits_and_ablation.md).

**Off by default.** Nothing changes unless you set the flag.

---

## 1. What George asked

The paper compares Full AMARS (CF+CB+Temporal, **learned** weights) to a fixed  
CF+CB blend. That changes **two** things (signals **and** gating).  

He wants:

| System | Signals | Weights |
|---|---|---|
| Full AMARS | same as now | learned per user |
| **(e) Fixed mean** | **same** | average of AMARS weights (everyone identical) |
| **(f) Fixed val-tuned** | **same** | best fixed mix on validation NDCG@10 |

Under the project’s `FUSION_BLEND_MODE=no_trending`, “same signals” means  
**CF + CB + Temporal** (trending weight is redistributed; Temporal capped at 10%) —  
exactly what Full AMARS scores today.

---

## 2. Flag

| Variable | Values | Meaning |
|---|---|---|
| `AMARS_GEORGE_P2` | `0` (default) / `1` | Add rows (e) and (f) |

Works with any gate (`mse` / `bpr` / `ndcg`). For the paper comparison, use the **default MSE gate**.

```bash
cd /Users/deepakjhanji/Downloads/AMARS
source .venv/bin/activate

# Amazon first (faster)
AMARS_FAST=1 AMARS_GEORGE_P2=1 python -m amazon_eval.run_amars

# MovieLens (long)
caffeinate -i env AMARS_FAST=1 AMARS_GEORGE_P2=1 python -m evaluation.thesis_baselines \
  2>&1 | tee outputs/george_p2_movielens.log
```

Log must show:

```text
George Point 2 (fixed same-signal blends): on
```

---

## 3. Where results go

| Run | Folder |
|---|---|
| MovieLens, MSE gate + Point 2 | `outputs/george_p2/` |
| Amazon, MSE + Point 2 | `outputs/amazon_videogames/amars/george_p2/` |
| With another gate, e.g. ndcg | `outputs/george_ndcg/george_p2/`, etc. |

Original folders without the flag are **not** overwritten.

---

## 4. How to read the result

Compare **Full AMARS** to **(e)** and **(f)** only (same signals):

- Full AMARS **higher** → per-user gate helps  
- Fixed **higher or tied** → gate adds nothing beyond a good fixed mix  

Rows (a)–(d) are unchanged reference baselines (CF/CB only).

---

## 4b. Amazon results (recorded)

MSE gate, `AMARS_GEORGE_P2=1`. Folder: `outputs/amazon_videogames/amars/george_p2/`.

| System | NDCG@10 |
|---|---|
| Full AMARS (learned per user) | **0.0064** [0.0057, 0.0070] |
| (e) Fixed same-signal (mean: cf=0.50, cb=0.40, temp=0.10) | **0.0064** [0.0057, 0.0071] |
| (f) Fixed same-signal (val-tuned: cf=0.00, cb=0.95, temp=0.05) | **0.0096** [0.0088, 0.0105] |
| (d) CF+CB val-tuned (w_cf=0.05) — *different signals* | 0.0097 |

**Reading:** (e) ties Full AMARS → with the average mix, the gate adds nothing.  
(f) clearly beats Full AMARS → a good **fixed** same-signal mix is better than learned per-user weights.  
So on Amazon, Point 2 says: **the gate does not help accuracy** once signals are held fixed.

### MovieLens results (recorded)

MSE gate, `AMARS_GEORGE_P2=1`. Folder: `outputs/george_p2/`.

| System | NDCG@10 |
|---|---|
| Full AMARS (learned per user) | **0.0438** [0.0432, 0.0444] |
| (e) Fixed same-signal (mean: cf=0.55, cb=0.35, temp=0.10) | **0.0436** [0.0430, 0.0442] |
| (f) Fixed same-signal (val-tuned: cf=0.60, cb=0.40, temp=0.00) | **0.0456** [0.0450, 0.0462] |
| (d) CF+CB val-tuned (w_cf=0.60) — *same as (f) here* | 0.0456 |

**Reading:** (e) ≈ Full AMARS (CIs overlap) → mean fixed mix matches the gate.  
(f) beats Full AMARS and picks **temp=0** (pure CF+CB 0.60/0.40) → best fixed same-signal mix drops Temporal and equals the old CF+CB tuned blend.  
So on MovieLens too: **learned per-user gating does not beat a good fixed mix** when signals are held comparable; Temporal at the mean 10% does not help vs a tuned CF+CB-only fixed mix.

---

## 5. Files

| File | Role |
|---|---|
| `evaluation/george_point2.py` | **New.** Mean weights, val-tuned grid, fixed fuse/recommend |
| `config.py` | `AMARS_GEORGE_P2` flag + `outputs/.../george_p2` routing |
| `evaluation/thesis_baselines.py` | Adds (e)/(f) when flag on |
| `amazon_eval/run_amars.py`, `amazon_eval/config.py` | Same for Amazon |

---

## One-sentence summary

`AMARS_GEORGE_P2=1` adds two fixed-weight systems that use the same CF/CB/Temporal mix as Full AMARS, so only the gate is tested; default runs are unchanged.
