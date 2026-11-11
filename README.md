# Facade material classification — Trondheim

Predicting exterior wall (and optionally roof) material for buildings in Trondheim
from street-level imagery, using SEFRAK facade cladding (`fasade`, rubrikk 20) as labels.
Methodologically follows Sun et al. (2025) with Wang (2026) as a reference for
domain adaptation.

## Setup

Requires Python 3.13 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -e ".[dev]"
cp .env.example .env            # add your API tokens, never commit .env
```

## Data

| Source | How to get it | Where it goes |
|---|---|---|
| SEFRAK buildings | Fetched by `scripts/00_fetch_sefrak.py` from Riksantikvaren's OGC API (https://api.ra.no/KulturminnerSEFRAKbygninger) | `data/raw/sefrak.geojson` |
| Street-level images | Fetched by script (Mapillary API) | `data/raw/images/` (git-ignored) |

The study area is a polygon in `config/aoi_trondheim.geojson`; the API bbox is derived from it and results are clipped to it. Paths, the field name for facade codes and the class mapping
are all set in `config/config.yaml`.

## Running

```bash
python scripts/00_fetch_sefrak.py       # download SEFRAK inside the AOI
python scripts/01_sefrak_summary.py     # class distribution, missing values, map
python scripts/02_image_coverage.py     # how many buildings have Mapillary images nearby
pytest                                  # unit tests
```

## Repository layout

```
config/         configuration (YAML)
data/           raw / interim / processed data (git-ignored except .gitkeep)
notebooks/      exploration and result presentation only, no core logic
scripts/        numbered entry points for each pipeline step
src/facade/     package code
  config.py       loads config.yaml and .env
  data/           SEFRAK loading and label mapping
  imagery/        image source clients (Mapillary)
  evaluate/       train/test splits and metrics
tests/          unit tests
outputs/        figures and tables produced by scripts (git-ignored)
```