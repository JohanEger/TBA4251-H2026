# Tests

The 236 tests check the package in `src/facade/` and run in about 10 seconds with `pytest`. They follow four rules.

- **No network, tokens or data files.** API clients are tested with simulated responses, file handling with temporary folders, and models with synthetic data. The tests therefore run on GitHub Actions and on any machine without the project data.
- **Known answers where possible.** Many tests compare against an independent result, such as a geodesic azimuth from pyproj, a metric from scikit-learn or a decision function from a fitted model, rather than only checking that code runs.
- **The configuration is tested too.** Each step has a test that `config/config.yaml` holds valid settings, and the label mapping is checked against the decisions in `docs/decisions.md`.
- **PyTorch is optional.** Tests that need it build models without downloading weights and are skipped where PyTorch is not installed, as on GitHub Actions.

Coverage is 90% of the package (`pytest --cov=facade`). The uncovered lines are mainly plotting helpers and code that downloads model weights or calls external APIs.

## Test files

| Test file | Tests | What is checked |
|---|---|---|
| **Configuration and study area** | | |
| `test_config.py` | 5 | Paths resolve from the project root, unknown path keys and missing secrets give clear errors, the building ID column is read from the configuration |
| `test_aoi.py` | 6 | Bounding box of the study area, clipping drops points inside the box but outside the polygon, projected input, merging of several features, the project polygon is valid and covers Trondheim |
| **SEFRAK and labels (scripts 00–01)** | | |
| `test_ogc_api.py` | 4 | The OGC API client follows `next` links, stops on an empty page, finds collections by name and saves GeoJSON |
| `test_sefrak.py` | 5 | Ruins and removed buildings are excluded (D6), fill rates and code counts with empty values |
| `test_labels.py` | 36 | Facade codes are parsed from many formats, every mapping rule in D8–D10 gives the right class, a code in two classes is rejected, duplicate records are merged or excluded as in D11, the configured mapping matches the decisions, the shared class names match the configuration and the binary mapping (D18) |
| **Images and selection (scripts 02–06)** | | |
| `test_mapillary.py` | 6 | Search box size, cached responses, retries on rate limits, distance and attribution columns, empty results |
| `test_selection.py` | 29 | Grid bearings and angle differences, **true bearing against the geodesic azimuth** including meridian convergence, ranking by angle, distance and date, one image per sequence, at most five per building, filters and attrition counts (D13) |
| `test_footprints.py` | 16 | Footprints prepared from FKB, **wall angles for known geometries**, line of sight with distance, facade angle and grid north, a fan of sight lines finds buildings beside the centre and does not see through other buildings, cameras inside footprints, short outline edges ignored (D14) |
| `test_download.py` | 14 | Stored and expired URLs, retries on server errors, no partial files after a failed download, existing files are skipped, brightness and contrast thresholds, fallback to the next ranked image |
| `test_scene.py` | 6 | Places365 categories in index order, building score and top categories, inclusive threshold, cleaning of the model weights (D15) |
| `test_review.py` | 19 | Parsing of review input, saving with undo, the last judgement counts, each image is shown once and kept for one building only (D16) |
| `test_orientation.py` | 10 | **EXIF orientations rotate a marked pixel to the right place**, upright RGB images, cached orientation lookups, the list of upside down images, the shared image loader rotates marked images 180° |
| **Label check and attrition** | | |
| `test_label_check.py` | 14 | The sample is stratified and reproducible, parsing of judgements, saving and clearing, disagreement per class and weighted by class size (D17) |
| `test_attrition.py` | 3 | Counts and shares per step and class, the last step each building reaches |
| **Dataset and folds (script 07)** | | |
| `test_dataset.py` | 8 | Labels, binary labels, upside down flags and coordinates in the dataset, numeric and string IDs match, polygons reduced to centroids, invalid input is rejected, the building ID column defaults to the configuration |
| `test_splits.py` | 9 | Grid cell IDs, **fold assignment balances non-timber and all buildings on a constructed example**, reproducible with a seed, no building or grid cell is split across folds, warnings for thin folds (D19) |
| **Models (scripts 08–10)** | | |
| `test_embeddings.py` | 13 | A second run computes nothing, only new images are embedded, changed settings recompute everything, progress is saved before a failure, mirrored images, preprocessing taken from the weights, feature vectors of the right size, fine-tuning run names (D20, D22) |
| `test_train.py` | 11 | Building weights give each class equal weight, mean probabilities per building, high scores on separable data, **no model is ever fitted on its test fold** (checked by recording the rows of every fit), prediction tables and their file names (D21) |
| `test_finetune.py` | 3 | Only the last blocks and the head change during training while frozen batch normalisation keeps its statistics, transform sizes, cross-validation runs end to end (D23) |
| **Evaluation and error analysis (script 11, notebooks 10–11)** | | |
| `test_metrics.py` | 10 | **Macro F1, balanced accuracy and accuracy equal scikit-learn**, weighted confusion matrices equal repeated rows, bootstrap resamples whole buildings or cells, paired differences are zero for identical predictions and correct for a perfect model, majority baseline, Wilson intervals against known values (D24) |
| `test_errors.py` | 5 | Binary mapping of judgements, error rates per group, joining image metadata, label errors against model errors, most confident predictions |
| `test_cam.py` | 4 | **The weights reproduce the classifier's decision function, and the mean of the class activation map plus the bias equals it**, normalisation, three-class models are rejected (D25) |