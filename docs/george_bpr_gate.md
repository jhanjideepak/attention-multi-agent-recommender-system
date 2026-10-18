# George's Point 1 — BPR-trained Fusion Gate

For train / validation / test, baselines, and ablation in plain language, see  
[`docs/evaluation_splits_and_ablation.md`](evaluation_splits_and_ablation.md).

A closer match to “train for top‑K” than BPR is the optional NDCG label gate — full write-up:  
[`docs/george_ndcg_gate.md`](george_ndcg_gate.md) (`AMARS_GATE=ndcg` → `outputs/george_ndcg/`).

This document records what was built to address George Lazaridis's first critique, how to switch it on, where results go, and what to keep in mind when reading them. It also records the speed-ups added earlier for the external baselines (NCF, LightFM, MultVAE), which the Amazon runs reuse.

For a plain-language explanation of George's two points, see `docs/george_feedback_simple.md`.

---

## 1. What George asked

The original fusion gate learns to pick the recommender (CF, CB or Temporal) that **guesses star ratings best** on the validation data (lowest MSE). But AMARS is judged on **how good the top-10 list is** (NDCG@10). These are different skills, so the gate was trained for the wrong test.

George's suggestion: **train the gate directly on ranking**, using BPR (Bayesian Personalised Ranking, Rendle et al., 2009).

---

## 2. What was built

An optional BPR gate, switched on with an environment variable. **Nothing was removed.** Without the switch, AMARS runs exactly as before.

### How the BPR gate works

1. For each user, take movies they rated **4 or higher during the validation period** (liked) and pair each with a **random movie they never rated** in training or validation (unseen). 10 pairs per user.
2. Look up each recommender's score for both movies. These are the same per-user min–max normalised scores the fusion step uses at test time.
3. A small **linear layer** turns the user's 7 features into 3 numbers, and a softmax (temperature 0.8) turns those into weights for CF, CB and Temporal.
4. Mix the scores with those weights. The loss is `−log σ(score_liked − score_unseen)`, which rewards weights that put the liked movie above the unseen one.
5. Train with Adam. **Only the gate is trained**; CF, CB and Temporal stay frozen.
6. At test time the weights go through the **same rules as before** (trending prior, 10% Temporal cap, 25% CF/CB floors), and evaluation is unchanged.

The gate is linear on purpose, so its coefficients can be reported in the same format as Table 4.

### No data leakage

- Recommenders are trained on the **train** split.
- The gate is trained on the **validation** split.
- Results are measured on the **test** split.

---

## 3. How to run it

| Variable | Values | Meaning |
|---|---|---|
| `AMARS_GATE` | `mse` (default) / `bpr` | Which gate to train |
| `AMARS_BPR_FLOORS` | `1` (default) / `0` | `0` removes the 25% CF/CB minimums for the BPR gate |

A typo in `AMARS_GATE` stops the run with an error instead of silently running the original.

```bash
source .venv/bin/activate

# Amazon Video Games (faster — try first)
AMARS_GATE=bpr python -m amazon_eval.run_amars
AMARS_GATE=bpr AMARS_BPR_FLOORS=0 python -m amazon_eval.run_amars

# MovieLens 20M
AMARS_GATE=bpr python -m evaluation.thesis_baselines
AMARS_GATE=bpr AMARS_BPR_FLOORS=0 python -m evaluation.thesis_baselines

# Original gate (same as running with no variable)
python -m evaluation.thesis_baselines
```

**Why run both versions:** if CB's weight rises above 25% when the floors are removed, that supports George's point that the old star-guessing labels were unfair to CB.

---

## 4. Where results are saved

BPR runs go to their own folders, so the original results are never overwritten.

| Run | MovieLens | Amazon |
|---|---|---|
| Original gate | `outputs/` (unchanged) | `outputs/amazon_videogames/amars/` (unchanged) |
| BPR | `outputs/george_bpr/` | `outputs/amazon_videogames/amars_george_bpr/` |
| BPR, no floors | `outputs/george_bpr_nofloors/` | `outputs/amazon_videogames/amars_george_bpr_nofloors/` |

Each folder has the same files as the original run:

- `thesis_evaluation_report.md` — results table, gate coefficients, user segments
- `thesis_results_with_ci.csv`
- `thesis_segmentation.csv`
- `thesis_fusion_coefficients.csv` — BPR gate coefficients, same layout as Table 4

The report's console log starts with a `Fusion gate: ...` line showing which gate produced it.

`main.py` is also redirected: with the switch on, its outputs go to a `george_bpr` / `george_bpr_nofloors` subfolder of `OUTPUTS_DIR`.

---

## 5. Reading the results — things to know

1. **Same 7 user features as the original gate**, so coefficients compare directly with Table 4. Two of them carry no information: CB strength is 1.0 for every user (profiles are length-normalised), so the CF/CB ratio just repeats CF strength. This is unchanged from the original gate.
2. **Test-time rules are unchanged.** Temporal is still capped at 10% (`FUSION_BLEND_MODE = "no_trending"`), so the gate's choice for Temporal is still largely overridden. The "no floors" switch only removes the 25% CF/CB minimums, not the Temporal cap.
3. **"In-sample training accuracy" means something different for BPR runs.** It is the share of training pairs where the liked movie scores higher than the unseen one, so it is **not** comparable with the original 0.639 (MovieLens) / 0.445 (Amazon).
4. **With floors on, CB can sit slightly below 25%.** The floors are applied and then the weights are rescaled to sum to 1. The original gate behaves the same way.
5. **Learning rate is 0.005**, higher than the 0.001 in George's example, because Amazon has relatively few users and therefore few training steps. Training loss is printed every 5 epochs, so you can check it has levelled off.

### Settings (`config.py`)

| Setting | Value | Meaning |
|---|---|---|
| `BPR_PAIRS_PER_USER` | 10 | Liked/unseen pairs per validation user |
| `BPR_EPOCHS` | 30 | Passes over all pairs |
| `BPR_BATCH_SIZE` | 4096 | Pairs per update |
| `BPR_LR` | 5e-3 | Adam learning rate |
| `BPR_WEIGHT_DECAY` | 1e-4 | L2 penalty on gate weights |
| `SOFTMAX_TEMPERATURE` | 0.8 | Shared with the original gate |

---

## 6. How it was checked

- **Original path unchanged:** with the switch off, the gate weights are identical to the committed original `agents/fusion_agent.py` (tested on a synthetic dataset with the real CF, CB and Temporal agents).
- **Maths correct:** the hand-written gradients match a numerical gradient check (difference about 1e-11).
- **Learns the right thing:** on test data where CB ranks liked items better, the gate moved about 86% of the weight to CB. Where the better recommender depended on a user feature, it learned a different mix for each group of users.
- **End to end:** all three settings (original, BPR, BPR without floors) ran fit → weights → top-10 recommendations, and wrote to the correct folders.

Not yet done at the time of writing: full runs on MovieLens and Amazon.

---

## 7. Files changed

| File | Change |
|---|---|
| `agents/bpr_gate.py` | **New.** Pair sampling, linear gate, BPR training (NumPy, no PyTorch needed) |
| `agents/fusion_agent.py` | Added a BPR branch in `fit()` and `get_weights()`; floors skipped when `AMARS_BPR_FLOORS=0`. Original logic kept as the default |
| `config.py` | Added `AMARS_GATE` / `AMARS_BPR_FLOORS` switches, BPR settings, and BPR output folder routing |
| `evaluation/thesis_baselines.py` | BPR runs write to `outputs/george_bpr*/`; logs which gate is used |
| `amazon_eval/config.py` | BPR runs write to `outputs/amazon_videogames/amars_george_bpr*/` |
| `amazon_eval/run_amars.py` | Logs which gate is used |

---

## 8. Run time and speed-ups

### BPR gate

The BPR gate is tiny (7 inputs → 3 outputs) and trains in minutes with NumPy on the CPU. It doesn't need the Apple GPU (MPS). The slow parts of a run are the same as before: fitting CF / CB / Temporal and scoring every user. Expect roughly the same total time as the original runs:

- Amazon: about 1 hour
- MovieLens: several hours

### Fast user lookup (`AMARS_FAST=1`)

Most of an AMARS run was spent finding each user's ratings: `fusion_agent.py` scanned the whole training table (16 million rows on MovieLens) once per user, every time a user's weights were needed. With `AMARS_FAST=1`, the table is indexed by user once and each user's rows are looked up directly. The same rows come back in the same order, so features, weights and results are unchanged. It is off by default, and works with either gate.

```bash
AMARS_FAST=1 AMARS_GATE=bpr python -m evaluation.thesis_baselines
```

Checked on the full Amazon data, with the switch on vs off: the 7 features for all 46,810 users, the gate coefficients and training accuracy (0.445), the weights for all 31,940 test users, and 3,000 users' top-10 lists were all bit-for-bit identical.

| File | Change |
|---|---|
| `config.py` | `AMARS_FAST` switch (`0` default, `1` on; anything else raises an error) |
| `agents/fusion_agent.py` | `_user_rows()` lookup, used in `extract_features()` and in the validation-label loop of `fit()` only when the switch is on |
| `evaluation/thesis_baselines.py`, `amazon_eval/run_amars.py` | Log whether the switch is on |

### Speed-ups added earlier (external baselines)

These were added to `external_baselines/` for NCF, LightFM and MultVAE. The Amazon external-baseline runs (`python -m amazon_eval.run_external`) reuse the same model code, so they get the same speed-ups. They don't affect AMARS or the BPR gate.

| Speed-up | Where | Effect |
|---|---|---|
| **Apple GPU (MPS)** | `external_baselines/device.py` | NCF and MultVAE use CUDA if available, otherwise MPS on Apple Silicon, otherwise CPU |
| **Batched scoring** | `recommend_many()` in `ncf.py`, `multvae.py`, `lightfm_model.py` | Scores many users at once instead of one at a time in a Python loop |
| **LightFM cached matrices** | `_cache_reps()` in `lightfm_model.py` | Precomputes user and item vectors after training, so scoring is a matrix multiply instead of many `LightFM.predict` calls |

Batch sizes are in `external_baselines/config.py`:

| Setting | Value |
|---|---|
| `NCF_SCORE_USER_BATCH` | 64 users |
| `NCF_SCORE_ITEM_BATCH` | 4096 items |
| `MULTVAE_SCORE_USER_BATCH` | 256 users |
| `LIGHTFM_SCORE_USER_BATCH` | 1024 users |

**Known limitation:** the installed LightFM was built without OpenMP, so it trains on a single CPU thread whatever `LIGHTFM_THREADS` says. On MovieLens, 20 LightFM epochs took about 15 hours; on Amazon (much smaller after filtering), 20 epochs took about 12 seconds.

### Quick-test mode

For a fast "does it run" check before a full run:

```bash
AMARS_GATE=bpr python -m amazon_eval.run_amars --quick      # evaluates 2,000 test users
python -m amazon_eval.run_external --quick                  # fewer epochs, 2,000 users
```

Quick-mode numbers are for checking that everything runs, not for the thesis.
