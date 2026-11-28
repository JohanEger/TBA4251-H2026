# Data

| Source | How to get it | Licence | Where it goes |
|---|---|---|---|
| SEFRAK buildings | Riksantikvaren's OGC API (https://api.ra.no/KulturminnerSEFRAKbygninger), fetched by script 00 | NLOD | `data/raw/sefrak.geojson` |
| Street-level images | Mapillary API, fetched by scripts 02 and 04 | CC BY-SA 4.0 | `data/interim/mapillary/`, `data/raw/images/` |
| Building footprints (FKB-Bygning) | Geonorge, Trondheim (5001), FGDB in EUREF89 UTM 32, via a Norge digitalt party | Norge digitalt, not redistributable | `data/raw/fkb_bygning/` (see `paths.fkb_bygning`) |
| Study area | Municipality boundary from Kartverket | CC BY 4.0 | `config/aoi_trondheim.geojson` |
| Scene classifier (Places365 ResNet50) | Downloaded by script 05, categories in `config/places365_categories.txt` | MIT (CSAILVision/places365) | `data/models/` |
| ImageNet CNN weights | Downloaded by torchvision on first use | See torchvision | torch cache |
| Base map tiles in figures | Kartverket topografisk gråtone, fetched by contextily | CC BY 4.0 | contextily cache |
| Manual judgements | Made in this project, part of the method | MIT, as the code | `annotations/` (in git) |

Paths, field names, class mapping and all settings are in `config/config.yaml`.

## FKB-Bygning

FKB-Bygning is not openly available and is not included in the repository. It is used to select images that show the facade from the front (D14). Without it, set `selection.method: point` in `config/config.yaml` to use the point-based selection (D13), which is kept for this reason and for comparison.

## Mapillary images

The 1,557 downloaded thumbnails (1024 px on the long side) are not included in the repository, since they are large and licensed per photographer. Script 04 downloads them again from the image IDs in `data/interim/selected_images.csv`, which needs a Mapillary token in `.env`. The manual review (`annotations/image_review.csv`), the label check and the list of upside down images refer to these image IDs, so the same images are needed to reproduce the results. Contributors can delete or hide images on Mapillary, so a later download may miss some. Script 04 then falls back to the next ranked image of the building, but the review would have to be redone for the new images. Of the 877 images kept after review, 98% were taken by one contributor. The photographer and image link of every image are kept in `data/interim/filtered_images.csv` for attribution.

## Licences

The MIT licence of the repository covers the code and the manual judgements only. The data keeps the licences in the table above. Figures that show Mapillary images are CC BY-SA 4.0 and must credit the photographer, and figures with Kartverket base maps must credit Kartverket. FKB-Bygning may not be redistributed.