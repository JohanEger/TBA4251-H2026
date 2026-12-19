# Facade material classification — Trondheim

![Tests](https://github.com/JohanEger/TBA4251-H2026/actions/workflows/tests.yml/badge.svg)

Predicting the exterior wall material of buildings in Trondheim from street-level images, with SEFRAK facade cladding (`fasade`, rubrikk 20) as labels. The method follows Sun et al. (2025), with frozen ImageNet CNNs and logistic regression, and is evaluated with spatially blocked cross-validation. The main task is timber against non-timber, and timber, render and masonry is a secondary task.

## Results in brief

- Timber against non-timber reaches a macro F1 of 0.80 (95% interval 0.76 to 0.84) over 490 buildings under a spatially blocked split, against 0.43 for always predicting timber.
- A random split overestimates macro F1 by 0.05 in the binary task and 0.11 in the three-class task, and scores higher for all 15 models tried.
- A blind check of 100 buildings found that the 1975–95 SEFRAK labels match today's facade for 89 of 96 buildings that could be judged.

## Quick start

Requires Python 3.10 or newer. The results were produced with Python 3.13.11 on Windows, CPU only.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -e ".[dev,ml]"      # ml = torch and torchvision, needed from script 05 on
cp .env.example .env            # add MAPILLARY_TOKEN, never commit .env
pytest                          # 235 tests, about 10 seconds
```

`requirements-lock.txt` lists the exact package versions used for the results. All settings are in `config/config.yaml`.

The pipeline runs as numbered scripts, from fetching SEFRAK (`00_fetch_sefrak.py`) to evaluation (`11_evaluate.py`). It needs FKB-Bygning, which cannot be shared, and the Mapillary images, which are downloaded again with a token. See the documentation below before running it.

## Documentation

| Document | Content |
|---|---|
| [`docs/pipeline.md`](docs/pipeline.md) | Every script in order with what it writes, run times, manual judgements and notebooks |
| [`docs/data.md`](docs/data.md) | Data sources, how to get them and their licences, FKB-Bygning and the Mapillary images |
| [`docs/figures.md`](docs/figures.md) | Which notebook makes each figure in the report |
| [`docs/decisions.md`](docs/decisions.md) | The methodological choices (D0–D25) with alternatives and reasons |
| [`tests/README.md`](tests/README.md) | What each test file checks |

## Repository layout

```text
annotations/      manual judgements, part of the method (in git)
config/           config.yaml, study area, Places365 categories
data/             raw / interim / processed data (git-ignored except .gitkeep)
docs/             pipeline, data, figures and decision log
notebooks/        exploration and presentation of results, no core logic
outputs/          tables and figures written by scripts and notebooks (git-ignored)
scripts/          numbered entry points for each pipeline step (00–11)
src/facade/       package code
  config.py         loads config.yaml and .env
  aoi.py            study area polygon and bounding box
  viz.py            map style, class colours, scale bar, north arrow, flow chart
  data/             OGC API client, SEFRAK loading, label mapping, footprints, dataset table
  imagery/          Mapillary client, image selection, download, quality, scene filter, review, orientation
  model/            embeddings from frozen CNNs, logistic regression with cross-validation, fine-tuning
  evaluate/         attrition, label check, folds, metrics with bootstrap, error analysis, class activation maps
tests/            unit tests, one file per module
```

## Testing

```bash
pytest
pytest --cov=facade --cov-report=term-missing   # with coverage
```

The tests cover 90% of the package and use no network access, no API tokens and no files in `data/`. Many compare against a known answer, such as bearings against geodesic azimuths and metrics against scikit-learn. They run on GitHub Actions for every pull request and every push to `main`, on Python 3.10 to 3.13.

## Licence

The code and the manual judgements are released under the MIT licence (see [`LICENSE`](LICENSE)). The data keeps its own licences, listed in [`docs/data.md`](docs/data.md).

## Reference

Sun, K., Li, Q., Liu, Q., et al. (2025). Urban fabric decoded: High-precision building material identification via deep learning and remote sensing. *Environmental Science and Ecotechnology*, 24, 100538.