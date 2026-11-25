# Decision log

Choices that affect the method, data or results, with the alternatives considered
and the reason for the choice. Newest last.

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