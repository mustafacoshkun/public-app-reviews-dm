# Public mobile service reviews: a DeLone & McLean analysis with LLMs

Code and aggregate results for a study of citizen reviews of public-sector mobile apps in Türkiye
(central government and metropolitan municipality apps on Google Play). Each review is labeled with the
DeLone & McLean IS success dimensions it mentions (system quality, information quality, service quality,
use, user satisfaction, net benefits; plus "underlying service" and "irrelevant") and a sentiment for each
dimension. Labeling is done with large language models; accuracy is measured against a blind human gold
standard and a second human coder.

Raw review texts, user names and raw API responses are **not** included in this repository.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | data collection, prompt building, LLM client, batch annotation, evaluation, labeling tool |
| `prompts/` | prompts generated from the codebook (`src/build_prompt.py`) |
| `codebook.txt` | labeling codebook (definitions and Turkish examples) |
| `apps.yaml` | apps in scope: package name, level (central/local), sector |
| `gold/labels/` | human labels (review ID + labels only, no text) |
| `results/` | aggregate evaluation tables (CSV) |
| `config.example.yaml` | example configuration; copy to `config.yaml` |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp config.example.yaml config.yaml   # fill in endpoints and paths
export EVREN_API_KEY=...             # API keys are read from environment variables
```

## Reproducing the pipeline

```bash
# 1. collect reviews from Google Play into the local SQLite database
.venv/bin/python src/collect_reviews.py --all

# 2. export review texts for annotation (deduplicated)
.venv/bin/python src/export_reviews.py --dedup

# 3. build prompts from the codebook and annotate
.venv/bin/python src/build_prompt.py
.venv/bin/python src/annotate.py --input data/processed/full/reviews_unique.jsonl \
    --endpoint evren --model gemma-4-31b --variant detailed --run full_gemma31b_detailed

# 4. evaluate against the gold standard and the second coder
.venv/bin/python src/evaluate_pilot.py --batch gold02 --runs gold02_gemma31b_detailed
.venv/bin/python src/evaluate_coders.py --a gold02 --b gold02_c2 \
    --run gold02_gemma31b_detailed --out gold02_coders
```

Annotation runs resume where they stopped; every call (model, prompt, raw response, timing) is logged
locally for reproducibility. Model calls use temperature 0 and a fixed seed, with thinking mode disabled.

## Re-fetching reviews

Label files contain Google Play review IDs only. Review texts can be retrieved again with
`google-play-scraper` for the package names in `apps.yaml` and joined on `review_id`. Reviews that were
deleted or edited by their authors after collection cannot be recovered in their original form.

## Privacy

Only public reviews were used. User names, profile photos and user IDs were never sent to any model and
are not stored in this repository.
