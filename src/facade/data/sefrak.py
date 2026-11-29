"""Load and summarise SEFRAK buildings."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

# SEFRAK facade cladding codes (rubrikk 20), product specification v3 section 5.1.22
FASADE_NAMES: dict[int, str] = {
    10: "Ingen kledning utenpå konstruksjonen",
    20: "Kledning av jord, torv mv.", 21: "Jord-, torv-, mosekledning",
    22: "Neverkledning", 23: "Hud-, tekstilkledning", 29: "Annen kledning av jord/torv",
    30: "Kledning av tre", 31: "Ubearbeidet trevirke",
    32: "Horisontalt trepanel, supanel", 33: "Horisontalt trepanel, høvlet kantprofil",
    34: "Horisontalt trepanel, høvlet og pløyd", 35: "Vertikalt over-/underliggerpanel",
    36: "Vertikalt over-/underligger, høvlet", 37: "Vertikalt låvepanel",
    38: "Vertikalt trepanel, høvlet og pløyd", 39: "Annen trekledning",
    40: "Kledning av steinmaterialer", 41: "Villskifer", 42: "Hoggen skifer",
    43: "Plater av annen naturstein", 44: "Keramiske fliser, teglstein",
    45: "Spikertegl", 49: "Annen steinkledning",
    50: "Kledning av sementvarematerialer", 51: "Sement-/kalkpuss",
    52: "Plater av betong", 53: "Plater av asbestsement (eternit)",
    54: "Andre typer kunststein", 59: "Annen puss/kunststeinkledning",
    60: "Kledning av plater", 61: "Stål bølgeplater", 62: "Aluminium bølgeplater",
    63: "Andre bølgeplater av metall", 64: "Flate plater av metall",
    65: "Cellulose bølgeplater (onduline)", 66: "Plater av finer / trefiberplater",
    67: "Plater av glass / fiberglass", 69: "Annen platekledning",
    70: "Kledning av papp, plast mv.", 71: "Kledning av papp", 72: "Kledning av plast",
    79: "Annen foliekledning", 90: "Annen type fasadekledning",
}

# SEFRAK wall construction codes (rubrikk 19), product specification v3 section 5.1.39
YTTERVEGG_NAMES: dict[int, str] = {
    10: "Trekonstruksjon", 11: "Gammekonstruksjon", 12: "Grind- eller stavkonstruksjon",
    13: "Reisverk", 14: "Sleppekonstruksjon", 15: "Lafteverk", 16: "Skjelterverk",
    17: "Bindingsverk", 19: "Annen ytterveggskonstruksjon i tre",
    20: "Murkonstruksjon (massiv)", 21: "Mur av naturstein, fuget eller tørr",
    22: "Mur av teglstein", 23: "Mur av slaggstein, betongstein (sementstein)",
    29: "Annen type massiv steinmur",
    30: "Støpt konstruksjon (massiv)", 31: "Stampejordkonstruksjon",
    32: "Betongkonstruksjon", 33: "Konstruksjon av plast", 39: "Annen type støpt mur",
    40: "Metallkonstruksjon (rammeverk)", 41: "Støpejernkonstruksjon",
    42: "Stålkonstruksjon", 43: "Aluminiumkonstruksjon",
    49: "Annen type veggkonstruksjon i metall",
    50: "Blandingskonstruksjon", 51: "Utmurt bindingsverk", 52: "Kubbekonstruksjon",
    53: "Betong rammeverk og utmuring", 59: "Annen blandingskonstruksjon",
    90: "Annen type ytterveggkonstruksjon",
}

def load_sefrak(path: Path | str) -> gpd.GeoDataFrame:
    """Read SEFRAK data in WGS84."""
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(4326)


def exclude_removed(gdf: gpd.GeoDataFrame, status_field: str,
                    removed_status: int) -> gpd.GeoDataFrame:
    """Drop ruins and removed buildings (see D6)."""
    status = pd.to_numeric(gdf[status_field], errors="coerce")
    return gdf[status != removed_status].reset_index(drop=True)


def fill_rate(gdf: gpd.GeoDataFrame, fields: list[str]) -> pd.DataFrame:
    """Number and share of non-empty values per field. Missing fields report 0."""
    rows = []
    for field in fields:
        if field in gdf.columns:
            filled = gdf[field].notna() & (gdf[field].astype(str).str.strip() != "")
            rows.append({"field": field, "filled": int(filled.sum()),
                         "share": round(float(filled.mean()), 3) if len(gdf) else 0.0})
        else:
            rows.append({"field": field, "filled": 0, "share": 0.0})
    return pd.DataFrame(rows)


def code_counts(values: pd.Series, names: dict[int, str] | None = None) -> pd.DataFrame:
    """Count per code, with an optional description column and share of total."""
    codes = pd.to_numeric(values, errors="coerce").astype("Int64")
    counts = codes.value_counts(dropna=False).sort_index()
    out = counts.rename_axis("code").reset_index(name="n")
    if names is not None:
        out.insert(1, "name", out["code"].map(lambda c: names.get(c, "") if pd.notna(c) else "(missing)"))
    out["share"] = (out["n"] / out["n"].sum()).round(3)
    return out
