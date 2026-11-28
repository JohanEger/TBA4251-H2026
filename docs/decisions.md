# Decision log

Choices that affect the method, data or results, with the alternatives considered
and the reason for the choice. Newest last.

## D0 Python as programming language

- **Date:** 2026-11-29
- **Related:** project plan
- **Decision:** The program is written in Python, as a package in `src/facade/` with numbered scripts as entry points, notebooks for exploration and presentation, and tests with pytest.
- **Alternatives:** R, which has strong spatial and statistical packages but few pretrained CNNs and little support for running them. MATLAB, which has image processing and deep learning toolboxes but is licensed and closed. A compiled language such as C++ or Java, which is faster but has no comparable libraries for geodata and machine learning.
- **Reason:** Every step of the method has a mature open source library in Python. Geodata is read, reprojected and analysed with geopandas, shapely and pyproj, including the line of sight to building footprints and the grid for the spatial folds. PyTorch and torchvision provide the pretrained CNNs that Sun et al. (2025) compared, and the Places365 weights are released for PyTorch. scikit-learn provides the logistic regression and reference implementations of the metrics, which the tests compare against. Jupyter notebooks keep exploration and figures next to the code that makes them. Sun et al. also used Python and PyTorch, which makes the methods easier to compare. Speed is not a limitation, since the heavy computation runs in compiled libraries and the embeddings are computed once and cached. Author is more familiar with Python compared to the alternatives.

## D1 Follow Sun et al. (2025) rather than Wang (2026)

- **Date:** 2026-11-12
- **Related:** supervisor reply
- **Decision:** Use a supervised CNN approach with register labels, as in Sun et al.
- **Alternatives:** Domain adaptation with manually labelled images, as in Wang.
- **Reason:** SEFRAK provides labels for each building, which matches Sun et al.'s use of BBR. The supervisor confirmed choosing one study is acceptable.

## D2 Walls only

- **Date:** 2026-11-12
- **Related:** supervisor reply
- **Decision:** Classify exterior wall material only, not roofs.
- **Reason:** Confirmed sufficient by the supervisor. Keeps the scope suitable for 7.5 ECTS.

## D3 Mapillary instead of Google Street View

- **Date:** 2026-11-12
- **Decision:** Use Mapillary as the image source.
- **Alternatives:** Google Street View via the Static API (used by Sun et al.).
- **Reason:** Mapillary is openly licensed (CC-BY-SA), which is required for the project.
- **Deviation from Sun et al.:** yes

## D4 SEFRAK `fasade` as ground truth

- **Date:** 2026-11-12
- **Decision:** Use SEFRAK facade cladding (rubrikk 20) as labels.
- **Alternatives:** Manual labelling of images; `yttervegg` (wall construction).
- **Reason:** `fasade` describes the visible cladding, which is what street-level images show. Labels are from 1975–95, so some facades may have changed.
- **Deviation from Sun et al.:** yes (BBR replaced by SEFRAK)

## D5 Study area is Trondheim municipality (5001), including former Klæbu

- **Date:** 2026-11-12
- **Related:** #3, #4
- **Decision:** The AOI is the current municipality boundary from Kartverket.
- **Result:** 2,437 SEFRAK buildings: 2,266 from old Trondheim (1601), 167 from former Klæbu (1662), 4 registered as 5001.

## D6 Exclude ruins and removed buildings

- **Date:** 2026-11-12
- **Related:** #4, #5
- **Decision:** Exclude buildings with `sefrakStatus == 0` (ruin or removed object).
- **Reason:** They cannot show a facade in current images. Removes 273 buildings, leaving 2,164.

## D7 WGS84 for data exchange, EPSG:25832 for measurements

- **Date:** 2026-11-12
- **Decision:** Files and API calls use WGS84. Distances, bearings and grid cells are computed in ETRS89 / UTM 32N.
- **Reason:** APIs and the GeoJSON standard use WGS84, but distances and angles in degrees are distorted at Trondheim's latitude.

## D8 Code 50 mapped to render

- **Date:** 2026-11-12
- **Related:** #6
- **Decision:** `fasade` 50 (unspecified cement-based cladding) is treated as render.
- **Alternatives:** Exclude code 50 as ambiguous.
- **Reason:** 98% of buildings with code 50 have solid masonry walls (`yttervegg` 20). Among the specified codes in group 50, render (51) has 133 buildings against 3 for concrete or eternit (52, 53). Keeps 115 buildings.

## D9 Code 40 mapped to exposed masonry

- **Date:** 2026-11-12
- **Related:** #6
- **Decision:** `fasade` 40 (unspecified stone cladding) is treated as exposed masonry.
- **Alternatives:** Exclude code 40 as ambiguous.
- **Reason:** 25 of 26 buildings with code 40 have solid masonry walls. Brick and natural stone cannot be told apart in the labels, so they are combined in one class. Keeps 26 buildings.

## D10 Uncladded buildings resolved by wall construction

- **Date:** 2026-11-12
- **Related:** #6
- **Decision:** For `fasade` 10 (no cladding), the class is taken from `yttervegg`. Log construction (15) becomes timber, solid masonry (20–22) becomes exposed masonry, and other wall types are excluded.
- **Alternatives:** Exclude all uncladded buildings.
- **Reason:** Without cladding the wall construction itself is visible. Keeps about 110 buildings.

## D11 One record per building number

- **Date:** 2026-11-12
- **Related:** #6, M2
- **Decision:** SEFRAK records sharing a building number are merged to one building. Records without a facade code are ignored. If the remaining records map to the same class the building is kept, and if they conflict it is excluded.
- **Alternatives:** Keep all records; exclude every shared building.
- **Reason:** 8 pairs of records share building number and position, so they would match the same street-level images and give one image two labels. Six pairs agree, one pair has a missing label on one record (kept as render), and one pair conflicts (building 15406313, excluded).

## D12 Exclude spherical images

- **Date:** 2026-11-26
- **Related:** M2 exploration
- **Decision:** Only perspective and fisheye images are used. Spherical (360°) images are excluded.
- **Alternatives:** Reproject panoramas to a perspective view towards the facade.
- **Reason:** Spherical images make up about 3% of images near the sampled buildings. Reprojecting them adds complexity for little gain.

## D13 Image selection by view angle and distance

- **Date:** 2026-11-26
- **Related:** #18, #15, #17, D7, D12
- **Decision:** For each building, keep perspective and fisheye images whose camera stands 10 to 30 m from the SEFRAK point and whose heading differs by at most 20° from the bearing from camera to building. Rank images by view angle in 5° bins, then distance, then capture date (newest first). Keep at most one image per sequence and at most five per building. All images that pass the filters are also saved in ranked order (`ranked_images.csv`), so a later step can fall back to the next image when a selected one is unusable. Heading is `computed_compass_angle`, or `compass_angle` where missing. Bearings are computed in EPSG:25832 and corrected for meridian convergence (about 1.3°), since Mapillary headings refer to true north. Thresholds are in `config.yaml`.
- **Alternatives:** A threshold of 15° (889 buildings) or 25° (1,149 buildings) instead of 20° (1,037). Checking the line of sight against the facade normal from building footprints (OSM or FKB), which is closer to Sun et al. but adds a data source and a matching step.
- **Reason:** Sun et al. (2025) request an image on the line of sight perpendicular to the building, which Mapillary cannot do, so we choose among existing images. SEFRAK gives a point, not a footprint, so we can check that the camera looks at the building but not that the view is perpendicular to the facade. On all 103,379 usable candidates (`notebooks/04_image_selection.ipynb`), only 6% lie within 20° because most cameras point along the street. Images at 10 to 20° looked about as oblique as those at 20 to 35°, so the threshold does not find frontal views. It keeps the building near the centre of the image, within the middle 60% of the width for a phone camera with a field of view of about 65°. The 10 m minimum removes the closest grazing views and costs only 8 buildings. No class loses more than the others (timber 64%, render 65%, masonry 71% of buildings kept). Consecutive frames in a sequence are nearly identical, so one per sequence is enough. Oblique and blocked views are left to the Places365 filter (#20) and the manual check (#21), and faulty images such as black frames to a brightness check in #19. Footprints were left out for time and are the first candidate for improvement.

## D14 Image selection by line of sight to FKB footprints

- **Date:** 2026-11-27
- **Related:** #26, D13, D7
- **Decision:** Images are selected by casting lines of sight every 2.5° within ±15° of the camera heading (corrected to grid north), up to 30 m, against FKB-Bygning footprints. The building is seen if at least one line hits it before any other building. The line closest to the image centre gives the facade angle (between the line and the normal of the wall it hits, ignoring outline edges shorter than 2 m) and the distance to the facade. Images are kept with a facade angle of at most 45° and a distance of 3 to 30 m. Cameras up to 2.5 m inside a footprint are moved out to its nearest wall. Footprints are joined to SEFRAK on building number, and polygons without a building number are not used as obstacles. Ranking, one image per sequence and five per building are as in D13, and the point-based method is kept in the code for comparison.
- **Alternatives:** The point-based check (D13). A single line through the image centre (595 instead of 733 buildings). A facade angle threshold of 30° (674 buildings). OSM footprints, which are open but must be matched to SEFRAK by location, with a risk of picking the neighbouring house in rows of attached buildings.
- **Reason:** The point-based check only showed that the camera looks towards the building, and images at 10 to 20° were as oblique as those at 20 to 35°, some showing the neighbouring building. Checking the line of sight against the wall it hits follows Sun et al. (2025), whose four sight lines are each perpendicular to a facade, and also detects buildings standing in the way. Since we cannot place the camera, the building is allowed anywhere within the central ±15° of the image. The facade angle has two clear peaks, frontal views and lines along the street, so a threshold of 45° in the valley between them is robust. Camera positions inside footprints were a median of 1.25 m from the edge, which matches position error and eaves. FKB-Bygning carries the matrikkel building number, so 2,025 of 2,085 labelled buildings match exactly. 733 buildings keep images (timber 574, render 114, masonry 45), against 1,037 with D13, but the images show the facade from the front and unobstructed by buildings. FKB is distributed under the Norge digitalt licence via NTNU and is not in the repository.

## D15 Places365 scene filter

- **Date:** 2026-11-27
- **Related:** #20, #28
- **Decision:** Every image is classified with the ResNet50 released by the Places365 authors. An image is kept if the summed probability of 39 building-related scene categories (listed in `config.yaml`, including street, alley, downtown and residential_neighborhood) is at least 0.5. Class probabilities are cached so the rule can be changed without running the model again. The decision is not used as the final filter (see #24), but kept for comparison.
- **Alternatives:** VGG16 as in Sun et al. (2025), which is only published for Caffe. Leaving out the street scene categories, or other thresholds.
- **Reason:** Sun et al. remove images without a facade with a Places365 classifier. In a manual check of 25 kept and 25 removed images, 52% of the kept images did not show a facade clearly enough to judge the cladding, and 20% of the removed ones did. No threshold improved this, since the street categories score high for both facades and street views, and leaving them out raised the share of good images to about 70% at the cost of 30 to 50% of the facade images. The filter is therefore not sufficient on its own for Trondheim, and the images are reviewed by hand (#28).

## D16 Manual review of all images

- **Date:** 2026-11-27
- **Related:** #28, D15
- **Decision:** Every downloaded image is reviewed by hand and kept if a building wall near the centre of the image is visible clearly and large enough to judge its cladding material. Images are shown in pages grouped by building, without the label. The decisions are stored in `annotations/image_review.csv` in the repository and used as the filter, while the Places365 decision (D15) is kept for comparison. Images selected for two buildings are kept for the building with the smallest facade angle if the labels agree, and dropped if they differ.
- **Alternatives:** The Places365 filter alone, either as configured or without the street scene categories.
- **Reason:** The check in #20 showed that Places365 keeps many street views. Sun et al. (2025) also curated their dataset by hand. The full review makes it possible to evaluate the filter on every image. 877 of 1,553 images (56%) show a facade, leaving 490 buildings (timber 363, render 89, masonry 38). Against the review, the configured Places365 rule has 64% precision and 81% recall, and the best automatic rule (no street categories, threshold 0.3) 83% precision and 78% recall. Manual review loses no facade images and keeps no images without a facade, at the cost of about an hour of work. The criterion is a judgement and was applied by one reviewer, which is a limitation.

## D17 Criteria for the blind label check

- **Date:** 2026-11-27
- **Related:** #21
- **Decision:** A stratified sample of 100 buildings with at least one kept image (40 timber, 35 render, 25 masonry, seed 21) is judged blind, without the label. The main cladding of the walls is recorded. Mixed facades are judged by the main facade, usually the one facing the street, and noted as mixed. For buildings with a shopfront, the walls above it are judged. Rusticated render is render, exposed brick or stone with offset joints and colour variation is masonry, and plates such as fibre cement are other. Buildings where the images show several buildings with no clear main one are recorded as cannot tell. The judgements are stored in `annotations/label_check.csv`, with the first judgement kept for buildings that were judged again.
- **Alternatives:** Showing the label and recording agree or disagree, which is faster but lets the label influence the judgement.
- **Reason:** A blind judgement gives an honest estimate of how well the 1975–95 labels match today's facades (research question 3). The criteria were sharpened during the check, so the disagreements were judged again blind, mixed with an equal number of agreements, and both rates are reported.

## D18 Binary timber versus non-timber as the main model

- **Date:** 2026-11-27
- **Related:** #22, #21, D8, D9
- **Decision:** The main model separates timber from non-timber (render and masonry merged, 127 buildings). The three-class model (timber, render, masonry) is trained and reported as secondary.
- **Alternatives:** Three classes as the main model, as in the plan. Dropping masonry.
- **Reason:** After M2, masonry has 38 buildings and 75 images, below the threshold of about 40 buildings set before M3, so a spatially blocked test fold would hold only a handful of masonry buildings and its scores would be very uncertain. The label check also found the boundary between render and masonry the least reliable (stone that looks rendered, D9). Timber versus non-timber is the distinction the data supports, and keeping the three-class model as secondary still shows how far the approach can go.

## D19 Folds balanced by class, grouped by grid cell or building

- **Date:** 2026-11-27
- **Related:** #35, D18
- **Decision:** Buildings are assigned to five folds in two ways. The spatial split assigns whole 500 m grid cells (EPSG:25832), and the random split assigns single buildings. In both, groups are shuffled with a fixed seed, sorted by their number of non-timber buildings, and each is given to the fold with the smallest share of non-timber buildings and of all buildings so far. All images of a building share its fold.
- **Alternatives:** Assigning cells to folds purely at random. A random split by image, as in Sun et al. (2025), which places images of the same building in training and test.
- **Reason:** The dataset is 94% central Trondheim and has 127 non-timber buildings, so purely random assignment of a few dense cells could leave a fold with almost no non-timber buildings. Using the same balanced assignment for both splits means they differ only in the grouping unit, so the gap between them measures spatial leakage rather than differences in class balance. The spatial split has 36 cells, and its folds hold 21 to 30 non-timber buildings, against 25 to 26 in the random split. Masonry is clustered in a few central cells, so the spatial folds hold 2 to 18 masonry buildings against 6 to 11 in the random split. Metrics are computed on the pooled out-of-fold predictions, but the three-class model is trained on as few as 20 masonry buildings in some spatial folds.

## D20 Frozen pretrained CNN as feature extractor

- **Date:** 2026-11-28
- **Related:** #36, D18, D19
- **Decision:** Each image is turned into a feature vector by EfficientNet-B0 with ImageNet weights from torchvision, with the classification layer removed and the weights frozen. Images are loaded upright, the shorter side is resized to 256 px and the central 224 × 224 px are kept, as for the torchvision weights. The mirrored image is embedded too. Embeddings are computed once and cached, and classifiers are trained on them.
- **Alternatives:** Fine-tuning the whole CNN, as Sun et al. (2025) did. ResNet50 as backbone. Resizing the whole image to a square instead of cropping.
- **Reason:** With 877 images of 490 buildings, fine-tuning millions of weights risks overfitting, and training five folds for two tasks and two splits on a laptop without a GPU would take hours. A frozen backbone with a small classifier is the usual approach for small datasets, and lets cross-validation run in seconds. The centre crop keeps the middle half to two thirds of the image width, which covers the ±15° around the image centre where the building is placed by the selection (D14), while removing neighbouring buildings at the edges. Fine-tuning is kept as an optional extension. Extraction took 64 s for 877 images on CPU.
- **Deviation from Sun et al.:** yes

## D21 Logistic regression on the embeddings with nested cross-validation

- **Date:** 2026-11-28
- **Related:** #37, D18, D19, D20
- **Decision:** Each image is represented by the mean of the embeddings of the image and its mirror. A logistic regression with standardised inputs is trained on the training folds. Images are weighted so that each class has the same total weight counted in buildings, and the images of a building share its weight. The regularisation strength C is chosen for each test fold from 0.0001 to 10 by leaving out each of the remaining folds in turn and scoring the pooled predictions with macro F1 over buildings, and the model is then refitted on all training folds. A building's prediction is the class with the highest mean probability over its images. The same procedure is run for the binary and the three-class task, under the spatial and the random split.
- **Alternatives:** A small neural network (MLP) or a support vector machine on the embeddings. Class weights per image instead of per building. Choosing C on the test fold or once for all folds. Majority vote over images instead of mean probability. A grid ending at C = 1.
- **Reason:** A linear model on frozen CNN features is a strong and stable baseline for a few hundred examples, and has few settings to tune. Weighting by building keeps buildings with many images from dominating, and balancing the classes counters the 363 to 127 imbalance in the binary task. Choosing C inside the training folds, with the same grouping as the outer split, keeps the test fold out of all choices. Mean probability uses the confidence of each image and handles buildings with one image. The grid first ended at 1, but four of five folds in the three-class spatial run chose that edge, so it was extended to 10 before the results were used. The chosen C then varied from 0.01 to 10 between folds, and macro F1 over buildings changed by at most 0.024, so performance is not sensitive to C in this range and the grid was not extended further. The extended grid is kept even though its scores were slightly lower, since going back on the basis of test scores would leak the test folds into the choice. A full run takes about 35 s on CPU.

## D22 Backbone and resolution comparison as a robustness check

- **Date:** 2026-11-28
- **Related:** #44, D20, D21
- **Decision:** The pipeline in D20 and D21 is run for the 13 ImageNet CNNs compared by Sun et al. (2025), DenseNet121, DenseNet161, DenseNet201, EfficientNet, MobileNetV2, MobileNetV3-Large, RegNetY, ResNet18, ResNet34, ResNet50, ResNet101, ResNet152 and ShuffleNet, at 224 px, and for EfficientNet-B0 also at 384 and 512 px. Where Sun et al. do not name the variant, EfficientNet-B0, RegNetY-1.6GF and ShuffleNetV2 x1.0 are used. Each model uses the preprocessing of its torchvision IMAGENET1K_V1 weights, with the resize scaled to the crop. EfficientNet-B0 at 224 px remains the main model, fixed before the comparison, and the other runs are reported as a robustness check.
- **Alternatives:** Choosing the best run on the cross-validated scores, as Sun et al. chose ShuffleNet as best of 13 models on their test set. Comparing only the main model.
- **Reason:** Sun et al. report that performance varies between architectures, and do not state the input size to the network, only that facade images are 512 × 512 px. Our facades fill a smaller part of the image than theirs, so higher resolution might matter more here. Selecting the best of 15 runs on the same folds used for evaluation would give an optimistic score, so the main model is not changed. Macro F1 over buildings for the binary task under the spatial split ranged from 0.746 (ResNet18) to 0.809 (DenseNet161) across the 13 architectures at 224 px, with no trend with model size, and ShuffleNet, best in Sun et al., scored 0.750. Resolution mattered more than architecture, as EfficientNet-B0 rose from 0.802 at 224 px to 0.833 at 384 px and 0.850 at 512 px (three-class 0.598, 0.654 and 0.654). The random split scored higher than the spatial split in 15 of 15 runs for both tasks, by 0.004 to 0.062 (mean 0.032) for the binary task and 0.045 to 0.123 (mean 0.093) for the three-class task. The runs share data and folds, so they are not independent tests, but the direction of the gap does not depend on the model.

## D23 Fine-tuning the last stage on CPU

- **Date:** 2026-11-28
- **Related:** #38, D20, D21, D22
- **Decision:** EfficientNet-B0 at 224 px, the main model, is fine-tuned for the binary task with its last stage, the final 1 × 1 convolution and the classifier trained, and the earlier blocks frozen, including their batch normalisation. Training uses random resized crops from the central square, horizontal flips and colour jitter, building-balanced sampling as in D21, AdamW with learning rate 1e-4 for the feature blocks and 1e-3 for the classifier, weight decay 0.01, cosine decay and a fixed eight epochs. The settings were fixed before any results and not tuned. Predictions average the image and its mirror, and the same spatial and random folds are used as for the frozen runs.
- **Alternatives:** Fine-tuning the whole network, as Sun et al. (2025) appear to have done, which needs a GPU. Choosing epochs and learning rates by an inner cross-validation. MobileNetV3-Large, which is faster on a CPU but is not the main model.
- **Reason:** Sun et al. do not report which layers were trained, nor epochs, learning rate or augmentation, so there is no recipe to follow. Training only the last stage keeps most of the ImageNet features, lowers the risk of overfitting on 490 buildings and makes cross-validation feasible on a CPU, at about 11 s per epoch and 7.5 min per split. Fine-tuning the main model means the comparison answers whether Sun et al.'s fine-tuning would have improved it. Tuning the settings on the test folds would leak them into the result, and an inner cross-validation would multiply the training time. Training loss fell from about 0.55 to about 0.15 in every fold. Macro F1 over buildings was 0.808 under the spatial split and 0.830 under the random split, against 0.802 and 0.853 for the frozen model, so fine-tuning gave no clear gain, and less than raising the resolution of the frozen model to 512 px (0.850 and 0.856). The gap between random and spatial splits fell from 0.052 to 0.022.
- **Deviation from Sun et al.:** partly (only the last stage is trained)

## D24 Evaluation with bootstrap intervals over buildings and grid cells

- **Date:** 2026-11-28
- **Related:** #39, D19, D21, D22, D23
- **Decision:** Models are evaluated on the pooled out-of-fold predictions, per building as the main level and per image as secondary, with macro F1, balanced accuracy, and precision, recall and F1 per class. Intervals are 95% percentile intervals from 2,000 bootstrap samples that resample whole buildings, with the images of a building kept together. As a check, the bootstrap is repeated resampling whole 500 m grid cells. Differences between splits and between models are computed on the same buildings with a paired bootstrap. Besides random minus spatial for every run, only the comparisons planned in D22 and D23 are tested (EfficientNet-B0 at 384 and 512 px, and fine-tuned, each against the main model). A majority-class baseline is reported for each task.
- **Alternatives:** Intervals per fold, or a t-test over the five folds. Resampling buildings only. Testing every pair of runs.
- **Reason:** Each building has one label and up to five images, so buildings are the unit the labels describe and images of one building are not independent. Five folds give too few values for a useful interval, while the bootstrap over 490 buildings uses all predictions. Neighbouring buildings are also not independent, and resampling grid cells shows how much the intervals widen when that is taken into account. It mattered for the three-class difference between splits, whose interval includes zero with grid cells resampled but not with buildings resampled, since the difference comes from masonry in a few cells. Pairing removes most of the variation between buildings, which overlapping intervals of separate scores would hide. Testing only planned comparisons keeps the number of tests small, and the ten that are reported are read as a pattern rather than as single tests.

## D25 Class activation maps to explain predictions

- **Date:** 2026-11-29
- **Related:** #40, D20, D21
- **Decision:** Predictions of the binary main model under the spatial split are explained with class activation maps. The logistic regression is refitted on the training folds of each building with the regularisation chosen there, and its weights, divided by the standardisation scale, are applied to the last 7 × 7 feature maps of EfficientNet-B0. The positive part of the map for the predicted class is drawn over the 224 px centre crop the model sees. Maps are shown for the four most confident errors per class and two confident correct predictions per class.
- **Alternatives:** Grad-CAM and Guided Backpropagation as in Sun et al. (2025). Occlusion maps. Explaining the three-class model.
- **Reason:** Sun et al. used Grad-CAM to show which parts of the image drive the classification. With global average pooling followed by a linear classifier, Grad-CAM reduces exactly to the class activation map of Zhou et al. (2016), whose mean plus the bias equals the decision function, so the map is exact and needs no gradients. The refitted models reproduce the saved out-of-fold probabilities to within 0.0002, and the pooled feature maps match the cached embeddings to within 1e-6, so the maps explain the predictions that were evaluated. The map is computed for the original image, while the predictions average the image and its mirror. The binary model is the main result and has a single decision function.
