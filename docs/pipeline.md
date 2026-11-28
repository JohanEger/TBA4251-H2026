# Running the pipeline

The scripts are numbered and run in order. Each reads its input from files written by the step before, and every result is a text file (CSV, GeoJSON or YAML) except images, the FKB geodatabase and the cached embeddings (`.npz`). The data each step needs is described in [`data.md`](data.md).

| Step | Script | Writes |
|---|---|---|
| Fetch SEFRAK buildings in the study area (`--list` shows the API collections) | `00_fetch_sefrak.py` | `data/raw/sefrak.geojson` |
| Map facade codes to classes, one record per building (D8–D11) | `01_label_sefrak.py` | `data/interim/sefrak_labelled.gpkg` |
| Find Mapillary images near each building, cached | `02_image_coverage.py` | `data/interim/candidate_images.csv`, `image_coverage.csv` |
| Select frontal, unobstructed images by line of sight to footprints (D14) | `03_select_images.py` | `data/interim/selected_images.csv`, `ranked_images.csv` |
| Download thumbnails and check brightness and contrast | `04_download_images.py` | `data/raw/images/`, `data/interim/downloaded_images.csv` |
| Places365 scene filter and manual review (D15, D16) | `05_filter_images.py` | `data/interim/filtered_images.csv` |
| Flag images that may be upside down | `06_image_orientation.py` | `data/interim/image_orientation.csv` |
| Build the dataset with labels and spatial and random folds (D19) | `07_build_dataset.py` | `data/processed/dataset.csv`, `outputs/folds.csv` |
| Extract embeddings with frozen CNNs, cached (D20, D22) | `08_extract_embeddings.py` | `data/processed/embeddings_<run>.npz` |
| Train logistic regression with nested cross-validation (D21) | `09_train.py` | `data/processed/predictions_<run>_<task>_<split>_*.csv`, `outputs/model_comparison.csv` |
| Fine-tune the last stage of EfficientNet-B0 (D23), `--folds 0` times one fold | `10_finetune.py` | predictions as above, `outputs/finetune_log_<run>.csv` |
| Evaluate all runs with bootstrap intervals (D24) | `11_evaluate.py` | `outputs/metrics.csv`, `outputs/differences.csv` |

Script 08 takes about 30 minutes for all 15 runs on a laptop CPU, script 10 about 15 minutes, and the rest a few minutes or less, apart from the API calls in 00, 02 and 04.

## Manual judgements

The files in `annotations/` are part of the method. `image_review.csv` is the image review (D16), `label_check.csv` the blind label check (D17) and `upside_down.csv` the images found upside down by hand.

## Notebooks

Notebooks are for exploration and presenting results, and all reusable logic is in `src/facade/`.

| Notebook | Content |
|---|---|
| `01`–`05` | Exploration of SEFRAK, image coverage and image selection |
| `06`–`09` | Scene filter, image review, label check and attrition (M2) |
| `10_evaluation.ipynb` | Metrics with intervals, confusion matrices, random against spatial split, model comparison |
| `11_error_analysis.ipynb` | Error map, errors by image properties, label errors against model errors, class activation maps |
| `12_report_figures.ipynb` | Flow chart of the method, spatial folds, example images per class, contributors |