"""Shared utilities for the LoL Tier 1 & Tier 2 Player Analytics Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset"
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VALID_TIERS = ("Tier 1", "Tier 2", "International", "Exclude")

# Standard RFC-4180 CSV options for DuckDB (needed because some team names contain commas in quotes,
# e.g., "University of California, Irvine", which may appear after the initial sniff window).
DUCKDB_CSV_OPTS = "header=true, delim=',', quote='\"', escape='\"', union_by_name=true, sample_size=20480"


def load_league_tiers(config_path: Path | None = None) -> pd.DataFrame:
    """Load config/league_tiers.json into a DataFrame with columns [league, year, tier, region]."""
    path = config_path or (DEFAULT_CONFIG_DIR / "league_tiers.json")
    if not path.exists():
        raise FileNotFoundError(
            f"League tier config not found at {path}. Run src/01_ingest_audit.py first."
        )

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    rows: list[dict[str, Any]] = []
    league_map = payload.get("league_tiers", payload)
    for league, entry in league_map.items():
        if league.startswith("_"):
            continue
        if isinstance(entry, dict) and "years" in entry:
            region = entry.get("region", "Unknown")
            years_map = entry["years"]
        elif isinstance(entry, dict):
            region = "Unknown"
            years_map = entry
        else:
            continue

        for year_str, tier in years_map.items():
            if tier not in VALID_TIERS:
                raise ValueError(
                    f"Invalid tier '{tier}' for ({league}, {year_str}). "
                    f"Expected one of {VALID_TIERS}."
                )
            rows.append(
                {
                    "league": str(league),
                    "year": int(year_str),
                    "tier": str(tier),
                    "region": str(region),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No (league, year) mappings found in {path}")
    return df.sort_values(["league", "year"]).reset_index(drop=True)


def export_table(
    df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    *,
    write_csv: bool = True,
    write_parquet: bool = True,
    write_json: bool = True,
) -> dict[str, Path]:
    """Write a DataFrame to .parquet, .csv, and .json for downstream analysis and web frontend."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    if write_parquet:
        p = out_dir / f"{stem}.parquet"
        df.to_parquet(p, index=False)
        paths["parquet"] = p

    if write_csv:
        p = out_dir / f"{stem}.csv"
        df.to_csv(p, index=False)
        paths["csv"] = p

    if write_json:
        p = out_dir / f"{stem}.json"
        # orient="records" with date_format="iso" is directly consumable by web frontends
        df.to_json(p, orient="records", date_format="iso", indent=None)
        paths["json"] = p

    return paths
