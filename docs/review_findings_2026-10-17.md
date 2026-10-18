# Review of code + outputs vs paper and George's feedback (17 Oct 2026)

Read-only review. No code was changed. Sources: `config.py`, `agents/fusion_agent.py`,
`agents/bpr_gate.py`, `agents/ndcg_gate.py`, `evaluation/ablation.py`, all CSVs/logs in `outputs/`.

---

## 1. Results so far (test NDCG@10)

| System | MovieLens | Amazon |
|---|---|---|
| CF only | 0.0156 | 0.0004 |
| CB only | 0.0140 | 0.0087 |
| CF+CB 0.5/0.5 | 0.0448 | 0.0078 |
| CF+CB validation-tuned | **0.0456** (w_cf 0.60) | **0.0097** (w_cf 0.05) |
| Full AMARS, MSE gate (paper) | 0.0438 | 0.0064 |
| Full AMARS, BPR gate | **0.0291** (much worse) | 0.0095 (≈ tuned) |
| Full AMARS, NDCG-label gate | 0.0437 (≈ MSE) | 0.0058 |

- MovieLens NDCG run (finished 18 Oct): 0.0437 [0.0431, 0.0443] vs MSE 0.0438 [0.0432, 0.0444] — identical.
  Only 18,381 users (~14%) got a real NDCG winner; 108,990 (~86%) fell back to the MSE label.
  Segment weights CF 0.43 / 0.44 / 0.49 (pre-cap, same reporting caveat as Section 3.2).
- BPR "no floors" run: never run (no `george_bpr_nofloors` folder).

---

## 2. What the BPR gate actually learned

| | MovieLens | Amazon |
|---|---|---|
| Raw gate weights (before floors) | CF 0.002, CB **0.996**, Temp 0.002 | similar, CB-dominated |
| After floors + renormalise | CF 0.20, CB 0.78, Temp 0.002 | CF 0.20, CB 0.78 |
| Same for sparse / medium / dense users? | **Yes, identical** | **Yes, identical** |
| Feature coefficients | all ≈ 0.00x; intercept does all the work | same |

**Meaning:** BPR did not learn a *per-user* mix. It learned **one global mix: "almost all CB"** for everyone.
- On Amazon that happens to be right (CB is the best single signal there), so it nearly ties the tuned blend.
- On MovieLens it is wrong (the best mix is 60% CF), so NDCG falls from 0.0438 to 0.0291.

**Why BPR picked CB:** negatives are sampled uniformly from ~15k items, so most are obscure films.
CB separates "liked film" vs "random obscure film" very easily (pair accuracy 0.856, loss flat from epoch 10).
But a real top-10 list has to beat *popular* unseen films, which is what CF is good at.
Random negatives are "easy negatives": they teach the wrong lesson for top-10 ranking.

**Fix options (pick one):**
1. Hard negatives: sample negatives from the user's top-100 CF/CB candidates (items they did not like/see).
2. Popularity-weighted negatives (sample proportional to item popularity).
3. Skip BPR and grid-search fixed weights directly on validation NDCG@10 (see Section 4, Variant B).

Even negative, this is a useful finding for the paper: **with a ranking objective, the 7 user features
carry almost no signal about which mix is best per user; the gate collapses to a global mix.**

---

## 3. Mismatches between paper and code (important)

### 3.1 Full AMARS never uses Trending
`config.py`: `FUSION_BLEND_MODE = "no_trending"`. In `fuse()`, the 2% Trending weight is moved to CF/CB
and Trending scores are never blended. The paper describes four signals including Trending at 2%.

### 3.2 Temporal cap explains the "10% vs 30%" puzzle
The gate outputs Temporal ≈ 0.25–0.34, but `fuse()` caps it at 0.10 (`FUSION_TEMPORAL_BLEND_MAX`)
and splits the excess 50/50 between CF and CB. So:
- The paper's 10% cap is **correct** for ranking.
- Table 5, Figure 4 and the explanation examples report the **pre-cap** gate weights, not the weights used.

Approximate **effective** weights actually used (MSE gate, MovieLens):

| Segment | CF | CB | Temporal | Trending |
|---|---|---|---|---|
| Sparse (5–20) | ~0.52 | ~0.38 | 0.10 | 0 |
| Medium (21–100) | ~0.54 | ~0.36 | 0.10 | 0 |
| Dense (>100) | ~0.58 | ~0.32 | 0.10 | 0 |

So Full AMARS is effectively "≈ 55/35 CF/CB + 10% Temporal", with CF moving only ~0.52→0.58 across users.
That is very close to the tuned 60/40 blend, which is why the results are so close.

### 3.3 Explanations are not built from the weights actually used
`explanation_agent.py` takes `FusionAgent.get_weights()` (pre-cap, includes trending). So
"Temporal 31% contribution" in an explanation is not what was used to rank (max 10%).
This weakens the paper's "explanations faithful to fusion weights" claim. Fix: explain with the
post-cap effective weights, or change the paper wording.

### 3.4 Table 3 ablation rows are mislabelled
From `evaluation/ablation.py`:

| Row in paper | What the code really runs |
|---|---|
| Full AMARS 0.0438 | CF + CB + Temporal (capped 10%), **no Trending** |
| Remove Temporal 0.0415 | CF + CB + **Trending 2%**, no Temporal (the only row that uses Trending) |
| Remove Trending 0.0395 | CF + CB + **Temporal uncapped (~30%)**, no Trending |
| Remove CF 0.0140 | = CB-only run |
| Remove CB 0.0156 | = CF-only run |

So "removing Trending costs −0.0043" is not true: Full AMARS has no Trending. That row really shows
**letting Temporal go from 10% to ~30% hurts**. Trending's effect is never measured cleanly.

### 3.5 Floors are not true floors
Floors (0.25) are applied, then weights are renormalised, so CB ends at ~0.24 (MSE) and CF at 0.20 (BPR).
Either renormalise first and then apply floors, or describe them as "approximately 25%".

### 3.6 Two of the 7 features are useless
CB profiles are length-normalised, so `cb_confidence` = 1.0 for every user and `cf_cb_ratio` = `cf_confidence`
(identical coefficients in every coefficient CSV). The gate really has 5 informative features.
Mention it in the paper or drop the two features.

---

## 4. George's Point 2 (fixed-weight comparison): not implemented yet

No code builds the fixed four-signal baseline. Given 3.1–3.2, the fair version is a fixed blend with the
**same signals and same caps as Full AMARS** (CF + CB + Temporal ≤ 0.10, no Trending), same for all users:

- **Variant A:** mean effective AMARS weights for everyone (≈ CF 0.54, CB 0.36, Temporal 0.10; compute exactly).
- **Variant B:** grid search on validation NDCG@10, w_temporal ∈ {0, 0.05, 0.10}, w_cf ∈ {0.30…0.80}, w_cb = rest.

Only re-scoring with existing components, no retraining. This is now the most important missing experiment.

---

## 5. Suggested order

1. Variant A and B fixed baselines (George Point 2), MovieLens + Amazon, with bootstrap CIs.
2. NDCG-gate runs are done on both datasets: no gain over MSE (labels mostly fall back to MSE).
3. BPR with hard or popularity-weighted negatives (optional); also the no-floors run.
4. Fix paper text: Trending not used in Full AMARS, Temporal cap / effective weights,
   Table 3 row labels, explanation wording, floors, the two constant features, "superior" → "inferior".
