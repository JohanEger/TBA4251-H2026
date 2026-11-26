# Facade material classification — Trondheim

![Tests](https://github.com/JohanEger/TBA4251-H2026/actions/workflows/tests.yml/badge.svg)

Predicting exterior wall material for buildings in Trondheim
from street-level imagery, using SEFRAK facade cladding (`fasade`, rubrikk 20) as labels.
Methodologically follows Sun et al. (2025).

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -e ".[dev]"
cp .env.example .env            # add your API tokens, never commit .env
```

## Data

| Source | How to get it | Licence | Where it goes |
|---|---|---|---|
| SEFRAK buildings | Riksantikvaren's OGC API (https://api.ra.no/KulturminnerSEFRAKbygninger) | NLOD | `data/raw/sefrak.geojson` |
| Street-level images | Mapillary API | CC-BY-SA 4.0 | `data/raw/images/` |
| Building footprints (FKB-Bygning*) | Geonorge, Trondheim (5001), FGDB in EUREF89 UTM 32, via a Norge digitalt party | Norge digitalt | `data/raw/fkb_bygning/` (see `paths.fkb_bygning`) |
| Scene classifier (Places365 ResNet50) | Downloaded automatically by `scripts/05_filter_images.py`, category list in `config/places365_categories.txt` | MIT (CSAILVision/places365) | `data/models/` |

The study area is a polygon in `config/aoi_trondheim.geojson`. Paths, field names
and the class mapping are set in `config/config.yaml`.

*FKB-Bygning is not openly available and is not included in the repository. It is used to select images that show the facade from the front (D14). Without it, set `selection.method: point` in `config/config.yaml` to use the point-based selection (D13)

## Running

```bash
python scripts/00_fetch_sefrak.py           # download SEFRAK buildings inside the AOI
python scripts/00_fetch_sefrak.py --list    # list collections offered by the API
python scripts/01_label_sefrak.py           # assign material classes, save data/interim/sefrak_labelled.gpkg
python scripts/02_image_coverage.py          # find Mapillary images near each building (cached)
```

## Testing

```bash
pytest
```

Tests run automatically on GitHub Actions for every pull request and every push to `main`, on Python 3.12 and 3.13. Tests use no network access and no API tokens, and do not depend on files in `data/`.

## Repository layout

```md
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
