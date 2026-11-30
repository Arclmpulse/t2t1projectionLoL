"""Step 2: Join ChainCC players + teams (2014-2026) and compute raw + context-adjusted game-level metrics.

Key design choices:
- Retains ALL years (2014-2026) for Tier 1, Tier 2, and International leagues (per config/league_tiers.json).
- Joins players to own team and opponent team on canonical (game_id, side), and to lane opponent on
  (game_id, opp_side, position) for 100% lossless alignment.
- Produces NO composite all-in-one rating: every raw metric is kept alongside its own separate
  context-adjusted residual (*_adj) and peer-standardized z-score (*_z).
- Uses Ridge regression (scikit-learn) with regularized champion/matchup/league/year fixed effects
  fitted within each (tier, position) cohort, plus statsmodels OLS diagnostics on numeric context terms.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import linalg, sparse
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (
    DEFAULT_CONFIG_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_PROCESSED_DIR,
    DUCKDB_CSV_OPTS,
    export_table,
    load_league_tiers,
)

# Full-game metrics adjusted for game context (year, league, champion, side, gamelength, pace, win/loss, and goldshare where applicable)
FULL_GAME_MODELS: list[dict[str, Any]] = [
    {
        "target": "dpm",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "gamelength_min_sq", "ckpm", "result_num", "earnedgoldshare"],
        "alpha": 25.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "damageshare",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "gamelength_min_sq", "result_num", "earnedgoldshare"],
        "alpha": 25.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "earned_gpm",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "gamelength_min_sq", "ckpm", "result_num"],
        "alpha": 25.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "cspm",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "gamelength_min_sq", "result_num"],
        "alpha": 25.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "dmg_per_gold",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "gamelength_min_sq", "ckpm", "result_num"],
        "alpha": 25.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "kp",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "ckpm", "result_num"],
        "alpha": 25.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "deaths_pm",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "ckpm", "result_num"],
        "alpha": 25.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "kda",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "ckpm", "result_num"],
        "alpha": 25.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "vspm",
        "cat_cols": ["year_str", "league", "champion", "side"],
        "num_cols": ["gamelength_min", "gamelength_min_sq", "result_num"],
        "alpha": 25.0,
        "positive_only_after_2017": True,  # Riot added Vision Score in mid-2017; zeros prior are N/A
    },
]

# Early-game (@15) laning metrics adjusted strictly for pre-15 context (year, league, champion, lane opponent champion, side).
# Intentionally excludes full-game result and gamelength to avoid post-treatment conditioning.
LANING_MODELS: list[dict[str, Any]] = [
    {
        "target": "golddiffat15",
        "cat_cols": ["year_str", "league", "champion", "opp_champion", "side"],
        "num_cols": [],
        "alpha": 40.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "xpdiffat15",
        "cat_cols": ["year_str", "league", "champion", "opp_champion", "side"],
        "num_cols": [],
        "alpha": 40.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "csdiffat15",
        "cat_cols": ["year_str", "league", "champion", "opp_champion", "side"],
        "num_cols": [],
        "alpha": 40.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "ka_at15",
        "cat_cols": ["year_str", "league", "champion", "opp_champion", "side"],
        "num_cols": [],
        "alpha": 40.0,
        "positive_only_after_2017": False,
    },
    {
        "target": "ka_diff_at15",
        "cat_cols": ["year_str", "league", "champion", "opp_champion", "side"],
        "num_cols": [],
        "alpha": 40.0,
        "positive_only_after_2017": False,
    },
]


def load_joined_games(
    data_dir: Path,
    tiers_df: pd.DataFrame,
    *,
    include_excluded: bool = False,
) -> pd.DataFrame:
    """Use DuckDB to join players + own team + opponent team + lane opponent across 2014-2026."""
    players_glob = str(data_dir / "chaincc-players-*.csv")
    teams_glob = str(data_dir / "chaincc-teams-*.csv")

    con = duckdb.connect()
    con.register("league_tiers", tiers_df)

    con.execute(
        f"""
        CREATE TEMP TABLE raw_players AS
        SELECT * FROM read_csv('{players_glob}', {DUCKDB_CSV_OPTS})
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE raw_teams AS
        SELECT * FROM read_csv('{teams_glob}', {DUCKDB_CSV_OPTS})
        """
    )

    tier_filter = "" if include_excluded else "AND lt.tier != 'Exclude'"

    query = f"""
        SELECT
            p.game_id,
            CAST(p.date AS TIMESTAMP) AS date,
            p.league,
            CAST(p.year AS INTEGER) AS year,
            p.split,
            CAST(p.playoffs AS BOOLEAN) AS playoffs,
            CAST(p.patch AS VARCHAR) AS patch,
            lt.tier,
            lt.region,
            p.team_name,
            p.opponent_team_name,
            p.side,
            p.position,
            TRIM(p.playername) AS playername,
            LOWER(TRIM(p.playername)) AS player_key,
            p.champion,
            opp_p.playername AS opp_playername,
            opp_p.champion AS opp_champion,
            CAST(p.result AS BOOLEAN) AS result,
            CASE WHEN p.result THEN 1.0 ELSE 0.0 END AS result_num,
            CAST(p.gamelength AS DOUBLE) AS gamelength,
            CAST(p.gamelength AS DOUBLE) / 60.0 AS gamelength_min,

            -- Raw player boxscore & rates
            CAST(p.kills AS DOUBLE) AS kills,
            CAST(p.deaths AS DOUBLE) AS deaths,
            CAST(p.assists AS DOUBLE) AS assists,
            CAST(p.teamkills AS DOUBLE) AS teamkills,
            CAST(p.teamdeaths AS DOUBLE) AS teamdeaths,
            (CAST(p.kills AS DOUBLE) + CAST(p.assists AS DOUBLE)) / GREATEST(CAST(p.deaths AS DOUBLE), 1.0) AS kda,
            CASE WHEN p.teamkills > 0 THEN (CAST(p.kills AS DOUBLE) + CAST(p.assists AS DOUBLE)) / CAST(p.teamkills AS DOUBLE) ELSE 0.0 END AS kp,
            CASE WHEN p.teamdeaths > 0 THEN CAST(p.deaths AS DOUBLE) / CAST(p.teamdeaths AS DOUBLE) ELSE 0.0 END AS death_share,
            CAST(p.kills AS DOUBLE) / (CAST(p.gamelength AS DOUBLE) / 60.0) AS kills_pm,
            CAST(p.deaths AS DOUBLE) / (CAST(p.gamelength AS DOUBLE) / 60.0) AS deaths_pm,
            CAST(p.assists AS DOUBLE) / (CAST(p.gamelength AS DOUBLE) / 60.0) AS assists_pm,
            CAST(p.firstblood AS BOOLEAN) AS firstblood,
            CAST(p.firstbloodkill AS BOOLEAN) AS firstbloodkill,

            CAST(p.damagetochampions AS DOUBLE) AS damagetochampions,
            CAST(p.dpm AS DOUBLE) AS dpm,
            CAST(p.damageshare AS DOUBLE) AS damageshare,
            CAST(p.damagetakenperminute AS DOUBLE) AS damagetakenperminute,
            CAST(p.damagemitigatedperminute AS DOUBLE) AS damagemitigatedperminute,
            CAST(p.damagetotowers AS DOUBLE) AS damagetotowers,

            CAST(p.totalgold AS DOUBLE) AS totalgold,
            CAST(p.earnedgold AS DOUBLE) AS earnedgold,
            CAST(p.earned_gpm AS DOUBLE) AS earned_gpm,
            CAST(p.earnedgoldshare AS DOUBLE) AS earnedgoldshare,
            CASE WHEN p.earnedgold > 0 THEN CAST(p.damagetochampions AS DOUBLE) / CAST(p.earnedgold AS DOUBLE) ELSE NULL END AS dmg_per_gold,

            CAST(p.total_cs AS DOUBLE) AS total_cs,
            CAST(p.cspm AS DOUBLE) AS cspm,
            CAST(p.minionkills AS DOUBLE) AS minionkills,
            CAST(p.monsterkills AS DOUBLE) AS monsterkills,

            CAST(p.wardsplaced AS DOUBLE) AS wardsplaced,
            CAST(p.wpm AS DOUBLE) AS wpm,
            CAST(p.wardskilled AS DOUBLE) AS wardskilled,
            CAST(p.wcpm AS DOUBLE) AS wcpm,
            CAST(p.controlwardsbought AS DOUBLE) AS controlwardsbought,
            CAST(p.controlwardsbought AS DOUBLE) / (CAST(p.gamelength AS DOUBLE) / 60.0) AS controlwards_pm,
            CAST(p.visionscore AS DOUBLE) AS visionscore,
            CAST(p.vspm AS DOUBLE) AS vspm,

            -- Early game laning stats (@10 and @15)
            CAST(p.goldat10 AS DOUBLE) AS goldat10,
            CAST(p.xpat10 AS DOUBLE) AS xpat10,
            CAST(p.csat10 AS DOUBLE) AS csat10,
            CAST(p.golddiffat10 AS DOUBLE) AS golddiffat10,
            CAST(p.xpdiffat10 AS DOUBLE) AS xpdiffat10,
            CAST(p.csdiffat10 AS DOUBLE) AS csdiffat10,
            CAST(p.goldat15 AS DOUBLE) AS goldat15,
            CAST(p.xpat15 AS DOUBLE) AS xpat15,
            CAST(p.csat15 AS DOUBLE) AS csat15,
            CAST(p.golddiffat15 AS DOUBLE) AS golddiffat15,
            CAST(p.xpdiffat15 AS DOUBLE) AS xpdiffat15,
            CAST(p.csdiffat15 AS DOUBLE) AS csdiffat15,
            CAST(p.killsat15 AS DOUBLE) AS killsat15,
            CAST(p.deathsat15 AS DOUBLE) AS deathsat15,
            CAST(p.assistsat15 AS DOUBLE) AS assistsat15,
            CAST(p.killsat15 AS DOUBLE) + CAST(p.assistsat15 AS DOUBLE) AS ka_at15,
            (CAST(p.killsat15 AS DOUBLE) + CAST(p.assistsat15 AS DOUBLE))
                - (CAST(opp_p.killsat15 AS DOUBLE) + CAST(opp_p.assistsat15 AS DOUBLE)) AS ka_diff_at15,

            -- Direct lane-opponent differentials
            CAST(p.dpm AS DOUBLE) - CAST(opp_p.dpm AS DOUBLE) AS dpm_vs_opp,
            CAST(p.earned_gpm AS DOUBLE) - CAST(opp_p.earned_gpm AS DOUBLE) AS earned_gpm_vs_opp,
            CAST(p.cspm AS DOUBLE) - CAST(opp_p.cspm AS DOUBLE) AS cspm_vs_opp,
            CAST(p.vspm AS DOUBLE) - CAST(opp_p.vspm AS DOUBLE) AS vspm_vs_opp,

            -- Team-level context from teams CSV
            CAST(t.team_kpm AS DOUBLE) AS team_kpm,
            CAST(t.ckpm AS DOUBLE) AS ckpm,
            CAST(t.totalgold AS DOUBLE) AS team_totalgold,
            CAST(opp_t.totalgold AS DOUBLE) AS opp_totalgold,
            (CAST(t.totalgold AS DOUBLE) - CAST(opp_t.totalgold AS DOUBLE)) / (CAST(p.gamelength AS DOUBLE) / 60.0) AS team_gold_diff_pm,
            CAST(t.dragons AS DOUBLE) AS team_dragons,
            CAST(t.opp_dragons AS DOUBLE) AS opp_dragons,
            CAST(t.barons AS DOUBLE) AS team_barons,
            CAST(t.opp_barons AS DOUBLE) AS opp_barons,
            CAST(t.towers AS DOUBLE) AS team_towers,
            CAST(t.opp_towers AS DOUBLE) AS opp_towers,
            CAST(t.firstdragon AS BOOLEAN) AS team_firstdragon,
            CAST(t.firsttower AS BOOLEAN) AS team_firsttower,
            CAST(t.firstbaron AS BOOLEAN) AS team_firstbaron,
            CAST(t.golddiffat15 AS DOUBLE) AS team_golddiffat15
        FROM raw_players p
        INNER JOIN league_tiers lt
            ON p.league = lt.league AND CAST(p.year AS INTEGER) = lt.year
        INNER JOIN raw_teams t
            ON p.game_id = t.game_id AND p.side = t.side
        INNER JOIN raw_teams opp_t
            ON p.game_id = opp_t.game_id AND p.side != opp_t.side
        INNER JOIN raw_players opp_p
            ON p.game_id = opp_p.game_id
            AND p.side != opp_p.side
            AND p.position = opp_p.position
        WHERE p.playername IS NOT NULL
          AND TRIM(p.playername) != ''
          AND p.gamelength IS NOT NULL
          AND p.gamelength > 0
          {tier_filter}
        ORDER BY date, game_id, side, position
    """
    return con.execute(query).df()


def _fit_fast_ridge(
    X: sparse.csr_matrix, y: np.ndarray, alpha: float
) -> tuple[np.ndarray, float]:
    """Exact Ridge regression with unpenalized intercept via normal equations (X^T X + alpha I) w = X^T y.

    Mathematically identical to sklearn.linear_model.Ridge(alpha=alpha, fit_intercept=True),
    but ~50-100x faster when n_samples >> n_features (~100k x 300).
    """
    n, p = X.shape
    y_mean = float(np.mean(y))
    yc = y - y_mean

    # Center implicitly using column means: Xc^T Xc = X^T X - n * mu * mu^T
    col_means = np.asarray(X.mean(axis=0)).ravel()
    XtX = (X.T @ X).toarray() - n * np.outer(col_means, col_means)
    Xty = np.asarray(X.T @ yc).ravel() - n * col_means * float(np.mean(yc))

    XtX[np.diag_indices(p)] += alpha
    coef = linalg.solve(XtX, Xty, assume_a="pos")
    intercept = y_mean - float(col_means @ coef)
    return coef, intercept


def fit_context_adjustments(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fit separate Ridge context-adjustment models per (tier, position, metric) and compute residuals + z-scores."""
    n_total = len(df)
    df["year_str"] = df["year"].astype(str)
    df["gamelength_min_sq"] = df["gamelength_min"] ** 2

    all_models = FULL_GAME_MODELS + LANING_MODELS
    diagnostics: list[dict[str, Any]] = []

    # Pre-allocate numpy arrays for O(1) assignment instead of repeated DataFrame.loc writes
    expected_arrs = {spec["target"]: np.full(n_total, np.nan, dtype=np.float64) for spec in all_models}
    adj_arrs = {spec["target"]: np.full(n_total, np.nan, dtype=np.float64) for spec in all_models}

    cohorts = df.groupby(["tier", "position"], sort=True).indices
    print(f"Fitting context-adjustment models across {len(cohorts)} (tier, position) cohorts and {len(all_models)} metrics...")

    for (tier, pos), idx in cohorts.items():
        sub = df.iloc[idx]
        idx_arr = np.asarray(idx, dtype=np.int64)

        # Cache one-hot encoding per unique categorical column tuple within this cohort
        cat_cache: dict[tuple[str, ...], tuple[sparse.csr_matrix, np.ndarray]] = {}

        for spec in all_models:
            target = spec["target"]
            cat_cols = spec["cat_cols"]
            num_cols = spec["num_cols"]
            alpha = spec["alpha"]

            y_all = sub[target].to_numpy(dtype=np.float64)
            valid_mask = np.isfinite(y_all)
            for nc in num_cols:
                valid_mask &= np.isfinite(sub[nc].to_numpy(dtype=np.float64))
            for cc in cat_cols:
                valid_mask &= sub[cc].notna().to_numpy()

            # Vision score was introduced mid-2017; exclude pre-2018 zero entries from vspm model fit
            if spec.get("positive_only_after_2017"):
                valid_mask &= ~((sub["year"].to_numpy() <= 2017) & (y_all <= 0))

            n_valid = int(valid_mask.sum())
            if n_valid < 50:
                continue

            cat_key = tuple(cat_cols)
            if cat_key not in cat_cache:
                enc = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=True)
                cat_vals = sub[cat_cols].fillna("__MISSING__").astype(str)
                X_cat_full = enc.fit_transform(cat_vals).tocsr()
                cat_cache[cat_key] = (X_cat_full, np.arange(len(sub)))
            X_cat_full, _ = cat_cache[cat_key]
            X_cat = X_cat_full[valid_mask]

            y = y_all[valid_mask]
            lo, hi = np.quantile(y, [0.001, 0.999])
            y_fit = np.clip(y, lo, hi)

            if num_cols:
                X_num_raw = sub.loc[sub.index[valid_mask], num_cols].to_numpy(dtype=np.float64)
                X_num_scaled = StandardScaler().fit_transform(X_num_raw)
                X = sparse.hstack([X_cat, sparse.csr_matrix(X_num_scaled)], format="csr")
            else:
                X_num_raw = None
                X = X_cat

            coef, intercept = _fit_fast_ridge(X, y_fit, alpha=alpha)
            y_pred = np.asarray(X @ coef).ravel() + intercept
            resid = y - y_pred

            r2 = float(r2_score(y_fit, y_pred))
            rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))

            # Statsmodels OLS summary on numeric context terms for interpretability
            ols_num_r2 = None
            ols_coefs: dict[str, float] = {}
            if num_cols and X_num_raw is not None:
                X_num_sm = sm.add_constant(X_num_raw, has_constant="add")
                ols_res = sm.OLS(y_fit, X_num_sm).fit()
                ols_num_r2 = round(float(ols_res.rsquared), 4)
                ols_coefs = {
                    col: round(float(c), 5)
                    for col, c in zip(num_cols, ols_res.params[1:])
                }

            target_positions = idx_arr[valid_mask]
            expected_arrs[target][target_positions] = y_pred
            adj_arrs[target][target_positions] = resid

            diagnostics.append(
                {
                    "tier": tier,
                    "position": pos,
                    "metric": target,
                    "n_valid": n_valid,
                    "n_features": int(X.shape[1]),
                    "ridge_alpha": alpha,
                    "r2": round(r2, 4),
                    "rmse": round(rmse, 4),
                    "mean_target": round(float(np.mean(y)), 4),
                    "std_target": round(float(np.std(y)), 4),
                    "std_residual": round(float(np.std(resid)), 4),
                    "ols_numeric_only_r2": ols_num_r2,
                    "ols_numeric_coefs": ols_coefs,
                }
            )

    # Attach all computed arrays in a single pass
    new_cols: dict[str, np.ndarray] = {}
    for spec in all_models:
        target = spec["target"]
        new_cols[f"{target}_expected"] = expected_arrs[target]
        new_cols[f"{target}_adj"] = adj_arrs[target]
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # Compute standardized z-scores (*_adj_z) within each (tier, year, position) peer group
    print("Computing peer-standardized z-scores within (tier, year, position)...")
    group_cols = ["tier", "year", "position"]
    z_cols: dict[str, np.ndarray] = {}
    for spec in all_models:
        adj_col = f"{spec['target']}_adj"
        z_col = f"{spec['target']}_adj_z"
        grp = df.groupby(group_cols)[adj_col]
        mean = grp.transform("mean").to_numpy()
        std = grp.transform("std").to_numpy()
        vals = df[adj_col].to_numpy()
        z_cols[z_col] = np.where(std > 1e-9, (vals - mean) / std, np.nan)
    df = pd.concat([df, pd.DataFrame(z_cols, index=df.index)], axis=1)

    # Drop temporary helper columns
    df = df.drop(columns=["year_str", "gamelength_min_sq"])

    # Canonicalize player display name: pick the most frequent capitalization per player_key
    name_counts = (
        df.groupby(["player_key", "playername"], sort=False)
        .size()
        .reset_index(name="n")
        .sort_values(["player_key", "n", "playername"], ascending=[True, False, True])
        .drop_duplicates("player_key")
    )
    canonical_map = dict(zip(name_counts["player_key"], name_counts["playername"]))
    df["playername_canonical"] = df["player_key"].map(canonical_map)

    return df, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build game-level raw and context-adjusted player metrics.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument(
        "--include-excluded",
        action="store_true",
        help="Include 'Exclude' tier leagues (offseason/amateur). Default filters them out.",
    )
    parser.add_argument(
        "--write-game-csv",
        action="store_true",
        help="Also write the ~900k-row game-level table as CSV (off by default to keep disk fast; Parquet is always written).",
    )
    args = parser.parse_args()

    t0 = time.time()
    tiers_df = load_league_tiers(args.config_dir / "league_tiers.json")
    print(f"Loaded {len(tiers_df)} (league, year) tier mappings.")

    print("Joining ChainCC players + teams (2014-2026) via DuckDB...")
    df = load_joined_games(args.data_dir, tiers_df, include_excluded=args.include_excluded)
    print(
        f"Loaded {len(df):,} player-game rows across {df['game_id'].nunique():,} games "
        f"({df['year'].min()}-{df['year'].max()}) in {time.time() - t0:.1f}s."
    )
    print("Rows by tier:")
    print(df.groupby("tier").size().to_string())

    t1 = time.time()
    df, diagnostics = fit_context_adjustments(df)
    print(f"Context adjustments finished in {time.time() - t1:.1f}s.")

    # Save game-level dataset (Parquet always; CSV optional due to ~450MB size)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = export_table(
        df,
        args.out_dir,
        "game_metrics",
        write_parquet=True,
        write_csv=args.write_game_csv,
        write_json=False,
    )
    print(f"Saved game-level metrics: { {k: str(v) for k, v in paths.items()} }")

    # Save model diagnostics (CSV + JSON)
    diag_df = pd.DataFrame(diagnostics)
    diag_df.drop(columns=["ols_numeric_coefs"]).to_csv(
        args.out_dir / "model_diagnostics.csv", index=False
    )
    with (args.out_dir / "model_diagnostics.json").open("w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)

    print("\n=== MODEL DIAGNOSTICS SUMMARY (mean R^2 across cohorts) ===")
    summary = (
        diag_df.groupby("metric")
        .agg(cohorts=("r2", "count"), mean_r2=("r2", "mean"), min_r2=("r2", "min"), max_r2=("r2", "max"))
        .round(4)
        .reset_index()
    )
    print(summary.to_string(index=False))
    print(f"\nTotal elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
