"""Step 3: Build season-level, career-by-tier, and cross-tier bridge tables (2014-2026).

Outputs saved to data/processed/ in .parquet, .csv, and .json formats:
- player_season_stats:    (player_key, year, tier, position) — retains all 2014-2026 rows
- player_career_by_tier:  (player_key, tier, position) — full career per tier and role
- player_t2_t1_bridge:    (player_key, position) — side-by-side Tier 2 vs Tier 1 comparison for cross-tier players

No composite all-in-one rating is created: raw tabulated stats sit alongside separate
context-adjusted residuals (*_adj) and peer-standardized z-scores (*_adj_z).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import DEFAULT_PROCESSED_DIR, export_table

RAW_MEAN_COLS = [
    "gamelength_min",
    "kills",
    "deaths",
    "assists",
    "kp",
    "death_share",
    "kills_pm",
    "deaths_pm",
    "assists_pm",
    "dpm",
    "damageshare",
    "damagetakenperminute",
    "damagemitigatedperminute",
    "damagetotowers",
    "earned_gpm",
    "earnedgoldshare",
    "dmg_per_gold",
    "cspm",
    "wpm",
    "wcpm",
    "controlwards_pm",
    "vspm",
    "golddiffat10",
    "xpdiffat10",
    "csdiffat10",
    "golddiffat15",
    "xpdiffat15",
    "csdiffat15",
    "killsat15",
    "deathsat15",
    "assistsat15",
    "ka_at15",
    "ka_diff_at15",
    "dpm_vs_opp",
    "earned_gpm_vs_opp",
    "cspm_vs_opp",
    "vspm_vs_opp",
    "ckpm",
    "team_gold_diff_pm",
]

ADJ_METRICS = [
    "dpm",
    "damageshare",
    "earned_gpm",
    "cspm",
    "dmg_per_gold",
    "kp",
    "deaths_pm",
    "kda",
    "vspm",
    "golddiffat15",
    "xpdiffat15",
    "csdiffat15",
    "ka_at15",
    "ka_diff_at15",
]


def _top_items(series: pd.Series, k: int = 3) -> str:
    counts = series.dropna().value_counts()
    if counts.empty:
        return ""
    return ", ".join(f"{name} ({int(cnt)})" for name, cnt in counts.head(k).items())


def _primary_item(series: pd.Series) -> str:
    counts = series.dropna().value_counts()
    return str(counts.index[0]) if not counts.empty else ""


def _unique_csv(series: pd.Series, max_items: int = 8) -> str:
    vals = list(dict.fromkeys(str(v) for v in series.dropna()))
    if len(vals) > max_items:
        return ", ".join(vals[:max_items]) + f" (+{len(vals) - max_items})"
    return ", ".join(vals)


def build_career_cross_tier_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Compute career-level cross-tier flags per player_key across all 2014-2026 games."""
    tier_stats = (
        df.groupby(["player_key", "tier"], sort=False)
        .agg(
            games=("game_id", "count"),
            first_year=("year", "min"),
            last_year=("year", "max"),
            first_date=("date", "min"),
            last_date=("date", "max"),
        )
        .reset_index()
    )

    # Pivot per tier
    wide_games = tier_stats.pivot(index="player_key", columns="tier", values="games").fillna(0).astype(int)
    wide_first_yr = tier_stats.pivot(index="player_key", columns="tier", values="first_year")
    wide_last_yr = tier_stats.pivot(index="player_key", columns="tier", values="last_year")
    wide_first_dt = tier_stats.pivot(index="player_key", columns="tier", values="first_date")

    flags = pd.DataFrame(index=wide_games.index)
    for tier_name, short in [("Tier 1", "tier1"), ("Tier 2", "tier2"), ("International", "intl")]:
        flags[f"career_games_{short}"] = wide_games[tier_name] if tier_name in wide_games.columns else 0
        flags[f"first_year_{short}"] = (
            wide_first_yr[tier_name].astype("Int64") if tier_name in wide_first_yr.columns else pd.Series(pd.NA, index=flags.index, dtype="Int64")
        )
        flags[f"last_year_{short}"] = (
            wide_last_yr[tier_name].astype("Int64") if tier_name in wide_last_yr.columns else pd.Series(pd.NA, index=flags.index, dtype="Int64")
        )
        flags[f"_first_dt_{short}"] = (
            wide_first_dt[tier_name] if tier_name in wide_first_dt.columns else pd.NaT
        )

    flags["career_games_total"] = (
        flags["career_games_tier1"] + flags["career_games_tier2"] + flags["career_games_intl"]
    )
    flags["played_tier1"] = flags["career_games_tier1"] > 0
    flags["played_tier2"] = flags["career_games_tier2"] > 0
    flags["played_intl"] = flags["career_games_intl"] > 0
    flags["is_cross_tier"] = flags["played_tier1"] & flags["played_tier2"]

    def classify_trajectory(row: pd.Series) -> str:
        t1 = bool(row["played_tier1"])
        t2 = bool(row["played_tier2"])
        intl = bool(row["played_intl"])
        if t1 and t2:
            dt1 = row["_first_dt_tier1"]
            dt2 = row["_first_dt_tier2"]
            if pd.notna(dt2) and pd.notna(dt1) and dt2 <= dt1:
                return "Tier 2 -> Tier 1 (Promoted)"
            return "Tier 1 -> Tier 2 (Demoted/Dropped)"
        if t1:
            return "Tier 1 Only"
        if t2:
            return "Tier 2 Only"
        if intl:
            return "International Only"
        return "Other"

    flags["cross_tier_trajectory"] = flags.apply(classify_trajectory, axis=1)
    flags = flags.drop(columns=["_first_dt_tier1", "_first_dt_tier2", "_first_dt_intl"])
    return flags.reset_index()


def aggregate_metrics(df: pd.DataFrame, group_cols: list[str], *, include_year_span: bool) -> pd.DataFrame:
    """Aggregate game-level raw and separate context-adjusted metrics over group_cols."""
    agg_spec: dict[str, tuple[str, str]] = {
        "playername": ("playername_canonical", "first"),
        "games": ("game_id", "count"),
        "wins": ("result_num", "sum"),
        "winrate": ("result_num", "mean"),
        "total_kills": ("kills", "sum"),
        "total_deaths": ("deaths", "sum"),
        "total_assists": ("assists", "sum"),
        "games_at15": ("golddiffat15", "count"),
        "games_vspm_adj": ("vspm_adj", "count"),
        "unique_champions": ("champion", "nunique"),
        "playoff_games": ("playoffs", "sum"),
    }

    if include_year_span:
        agg_spec["first_year"] = ("year", "min")
        agg_spec["last_year"] = ("year", "max")
        agg_spec["seasons_played"] = ("year", "nunique")

    for col in RAW_MEAN_COLS:
        if col in df.columns:
            agg_spec[col] = (col, "mean")

    for metric in ADJ_METRICS:
        adj_col = f"{metric}_adj"
        z_col = f"{metric}_adj_z"
        if adj_col in df.columns:
            agg_spec[adj_col] = (adj_col, "mean")
        if z_col in df.columns:
            agg_spec[z_col] = (z_col, "mean")

    grouped = df.groupby(group_cols, sort=True)
    out = grouped.agg(**agg_spec).reset_index()

    # Exact ratio KDA across all games in group (avoids upward bias of averaging per-game KDAs)
    out["kda"] = (out["total_kills"] + out["total_assists"]) / np.maximum(out["total_deaths"], 1.0)
    out["wins"] = out["wins"].astype(int)
    out["playoff_games"] = out["playoff_games"].astype(int)
    out["winrate_pct"] = out["winrate"] * 100.0

    # Metadata strings: primary league, primary team, primary region, top champions
    # Compute efficiently via value_counts on group keys
    meta_rows = []
    for col_name, src_col in [("primary_league", "league"), ("primary_team", "team_name"), ("region", "region")]:
        counts = (
            df.groupby(group_cols + [src_col], sort=False)
            .size()
            .reset_index(name="_n")
            .sort_values(group_cols + ["_n", src_col], ascending=[True] * len(group_cols) + [False, True])
            .drop_duplicates(group_cols)
            .rename(columns={src_col: col_name})
            .drop(columns=["_n"])
        )
        meta_rows.append(counts)

    for mdf in meta_rows:
        out = out.merge(mdf, on=group_cols, how="left")

    # Top 3 champions and distinct leagues/teams lists
    champ_counts = (
        df.groupby(group_cols + ["champion"], sort=False)
        .size()
        .reset_index(name="_n")
        .sort_values(group_cols + ["_n", "champion"], ascending=[True] * len(group_cols) + [False, True])
    )
    champ_top3 = (
        champ_counts.groupby(group_cols, sort=False)
        .head(3)
        .assign(_lbl=lambda d: d["champion"].astype(str) + " (" + d["_n"].astype(str) + ")")
        .groupby(group_cols, sort=False)["_lbl"]
        .agg(", ".join)
        .reset_index(name="top_champions")
    )
    leagues_list = (
        df.groupby(group_cols, sort=False)["league"]
        .agg(lambda s: ", ".join(dict.fromkeys(s.dropna().astype(str))))
        .reset_index(name="leagues_played")
    )
    teams_list = (
        df.groupby(group_cols, sort=False)["team_name"]
        .agg(lambda s: ", ".join(dict.fromkeys(s.dropna().astype(str))))
        .reset_index(name="teams_played")
    )

    out = (
        out.merge(leagues_list, on=group_cols, how="left")
        .merge(teams_list, on=group_cols, how="left")
        .merge(champ_top3, on=group_cols, how="left")
    )

    # Drop intermediate sum columns
    out = out.drop(columns=["total_kills", "total_deaths", "total_assists"])

    # Clean float rounding for readable CSV/JSON exports
    float_cols = out.select_dtypes(include=["float64", "float32"]).columns
    out[float_cols] = out[float_cols].round(4)
    return out


def build_t2_t1_bridge(career_df: pd.DataFrame) -> pd.DataFrame:
    """Create a side-by-side Tier 2 vs Tier 1 comparison table for cross-tier players in the same role."""
    keep_metrics = [
        "games",
        "winrate",
        "kda",
        "kp",
        "deaths_pm",
        "dpm",
        "damageshare",
        "earned_gpm",
        "earnedgoldshare",
        "dmg_per_gold",
        "cspm",
        "vspm",
        "golddiffat15",
        "xpdiffat15",
        "csdiffat15",
        "ka_at15",
        "ka_diff_at15",
        "dpm_adj",
        "damageshare_adj",
        "earned_gpm_adj",
        "cspm_adj",
        "dmg_per_gold_adj",
        "kp_adj",
        "deaths_pm_adj",
        "kda_adj",
        "vspm_adj",
        "golddiffat15_adj",
        "xpdiffat15_adj",
        "csdiffat15_adj",
        "ka_at15_adj",
        "ka_diff_at15_adj",
        "dpm_adj_z",
        "earned_gpm_adj_z",
        "cspm_adj_z",
        "golddiffat15_adj_z",
        "xpdiffat15_adj_z",
        "csdiffat15_adj_z",
        "ka_at15_adj_z",
        "ka_diff_at15_adj_z",
        "vspm_adj_z",
        "kda_adj_z",
        "first_year",
        "last_year",
        "primary_league",
        "region",
    ]
    t2 = career_df[career_df["tier"] == "Tier 2"][
        ["player_key", "playername", "position", "cross_tier_trajectory"] + keep_metrics
    ].copy()
    t1 = career_df[career_df["tier"] == "Tier 1"][
        ["player_key", "position"] + keep_metrics
    ].copy()

    bridge = t2.merge(t1, on=["player_key", "position"], how="inner", suffixes=("_t2", "_t1"))

    # Add separate metric deltas (Tier 1 minus Tier 2) — NO composite score
    delta_metrics = [
        "dpm_adj",
        "dpm_adj_z",
        "earned_gpm_adj",
        "earned_gpm_adj_z",
        "cspm_adj",
        "cspm_adj_z",
        "golddiffat15_adj",
        "golddiffat15_adj_z",
        "xpdiffat15_adj",
        "xpdiffat15_adj_z",
        "csdiffat15_adj",
        "csdiffat15_adj_z",
        "ka_at15_adj",
        "ka_at15_adj_z",
        "ka_diff_at15_adj",
        "ka_diff_at15_adj_z",
        "vspm_adj_z",
        "kda_adj_z",
        "winrate",
    ]
    for m in delta_metrics:
        bridge[f"delta_t1_minus_t2_{m}"] = (bridge[f"{m}_t1"] - bridge[f"{m}_t2"]).round(4)

    return bridge.sort_values(["games_t1", "games_t2"], ascending=[False, False]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build season-level and career-by-tier tables (2014-2026).")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    args = parser.parse_args()

    t0 = time.time()
    game_path = args.processed_dir / "game_metrics.parquet"
    if not game_path.exists():
        raise FileNotFoundError(f"{game_path} not found. Run src/02_build_metrics.py first.")

    print(f"Reading {game_path}...")
    df = pd.read_parquet(game_path)
    print(f"Loaded {len(df):,} player-game rows spanning {df['year'].min()}-{df['year'].max()}.")

    print("Computing career cross-tier flags...")
    flags_df = build_career_cross_tier_flags(df)

    # Same-year cross-tier flag: did this player appear in both Tier 1 and Tier 2 in that year?
    yr_tiers = df.groupby(["player_key", "year"], sort=False)["tier"].agg(set).reset_index()
    yr_tiers["played_t1_and_t2_this_year"] = yr_tiers["tier"].apply(
        lambda s: ("Tier 1" in s) and ("Tier 2" in s)
    )
    yr_tiers = yr_tiers.drop(columns=["tier"])

    print("Aggregating player_season_stats (player_key, year, tier, position)...")
    season_df = aggregate_metrics(
        df, ["player_key", "year", "tier", "position"], include_year_span=False
    )
    season_df = season_df.merge(flags_df, on="player_key", how="left").merge(
        yr_tiers, on=["player_key", "year"], how="left"
    )
    season_df = season_df.sort_values(["year", "tier", "games"], ascending=[False, True, False]).reset_index(drop=True)

    print("Aggregating player_career_by_tier (player_key, tier, position)...")
    career_df = aggregate_metrics(
        df, ["player_key", "tier", "position"], include_year_span=True
    )
    career_df = career_df.merge(flags_df, on="player_key", how="left")
    career_df = career_df.sort_values(["tier", "games"], ascending=[True, False]).reset_index(drop=True)

    print("Building player_t2_t1_bridge (cross-tier Tier 2 <-> Tier 1 same-role comparison)...")
    bridge_df = build_t2_t1_bridge(career_df)

    # Export all three tables to Parquet, CSV, and JSON
    for name, table in [
        ("player_season_stats", season_df),
        ("player_career_by_tier", career_df),
        ("player_t2_t1_bridge", bridge_df),
    ]:
        paths = export_table(table, args.processed_dir, name, write_csv=True, write_parquet=True, write_json=True)
        print(f"Exported {name}: {len(table):,} rows -> {', '.join(p.name for p in paths.values())}")

    print("\n=== AGGREGATION SUMMARY ===")
    print(f"Season rows by year range: {season_df['year'].min()}-{season_df['year'].max()} ({len(season_df):,} rows)")
    print("Career rows by tier:")
    print(career_df.groupby("tier").agg(rows=("player_key", "count"), total_games=("games", "sum")).to_string())
    print("\nCross-tier trajectory breakdown (unique players):")
    print(flags_df["cross_tier_trajectory"].value_counts().to_string())
    print(f"\nSame-role T2 <-> T1 bridge pairs: {len(bridge_df):,}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
