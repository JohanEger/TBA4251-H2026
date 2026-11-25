"""Assign material classes to SEFRAK buildings.

The class mapping is defined in `config/config.yaml` under `labels:`, 
following decisions D6 and D8–D11 in `docs/decisions.md`.

Steps (decisions in docs/decisions.md):
  1. exclude ruins and removed buildings (D6)
  2. map `fasade` / `yttervegg` codes to classes (D8-D10)
  3. merge records sharing a building number (D11)
  4. drop buildings without a class

Reads data/raw/sefrak.geojson, writes data/interim/sefrak_labelled.gpkg.

Usage:
  python scripts/01_label_sefrak.py
"""

from __future__ import annotations

from facade.config import load_config
from facade.data.labels import add_labels, class_summary, one_record_per_building
from facade.data.sefrak import FASADE_NAMES, code_counts, exclude_removed, load_sefrak

def main() -> None:
    cfg = load_config()
    s = cfg["sefrak"]

    raw = load_sefrak(cfg.path("sefrak"))
    standing = exclude_removed(raw, s["status_field"], s["removed_status"])
    print(f"{len(raw)} records, {len(standing)} standing")

    labelled = add_labels(standing, cfg["labels"], s["facade_field"], s["wall_field"])
    print("\nClasses before merging duplicates:")
    print(class_summary(labelled).to_string())

    excluded = labelled[labelled["label"].isna()]
    print("\nExcluded facade codes:")
    print(code_counts(excluded["facade_code"], FASADE_NAMES).to_string(index=False))

    buildings = one_record_per_building(labelled, s["building_id_field"])
    buildings = buildings[buildings["label"].notna()].reset_index(drop=True)
    print(f"\n{len(buildings)} labelled buildings after merging duplicates:")
    print(class_summary(buildings).to_string())

    out = cfg.path("interim") / "sefrak_labelled.gpkg"
    out.parent.mkdir(parents=True, exist_ok=True)
    buildings.to_file(out, driver="GPKG")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()