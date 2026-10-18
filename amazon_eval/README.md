# Amazon Video Games evaluation

Cross-dataset evaluation of AMARS + NCF / LightFM / MultVAE on Amazon reviews.

**Does not modify** MovieLens outputs, AMARS agent source, or `external_baselines` model files.  
Content signal = **light category + brand** multi-hot (not Tag Genome).

## Data

Configured in `amazon_eval/config.py`:

- Reviews: `/Users/deepakjhanji/Downloads/Video_Games.json`
- Meta: `/Users/deepakjhanji/Downloads/meta_Video_Games.json`

## Run

```bash
# Smoke test (faster)
python -m amazon_eval.run_all --quick

# Or separately
python -m amazon_eval.run_amars --quick
python -m amazon_eval.run_external --quick

# Full evaluation
python -m amazon_eval.run_amars
python -m amazon_eval.run_external
```

## Outputs (Amazon only)

| Path | Contents |
|------|----------|
| `outputs/amazon_videogames/amars/` | AMARS thesis-style CSV + MD |
| `outputs/amazon_videogames/external_baselines/` | NCF / LightFM / MultVAE + comparison MD |

MovieLens results under `outputs/thesis_*` and `outputs/external_baselines/` stay untouched.
