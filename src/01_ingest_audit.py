"""Step 1: Scan local ChainCC CSVs (2014-2026), audit schemas/nulls/joins, and draft config/league_tiers.json."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from common import (
    DEFAULT_CONFIG_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_PROCESSED_DIR,
    DUCKDB_CSV_OPTS,
    VALID_TIERS,
)

# Heuristic classification rules for LoL esports leagues (2014-2026).
# Every (league, year) pair found in the CSVs is classified into one of:
#   Tier 1 | Tier 2 | International | Exclude
# Users can review and edit config/league_tiers.json directly afterwards.

INTERNATIONAL_LEAGUES = {
    "WLDs",
    "Worlds",
    "WCS",
    "MSI",
    "FST",      # First Stand
    "EWC",      # Esports World Cup
    "MSC",      # Mid-Season Cup
    "RR",       # Rift Rivals
    "IEM",
    "IWCI",
    "IWCQ",
    "All-Star",
    "ASE",
    "ASI",
    "AG",       # Asian Games
    "Riot",
}

EXCLUDE_LEAGUES = {
    "KeSPA",    # Offseason/exhibition cup (mixed T1/T2 rosters)
    "DCup",     # Demacia Cup (offseason mixed T1/T2 rosters)
    "NEST",     # Offseason tournament
    "NESO",
    "WCG",
    "Showmatch",
    "AC",       # Showmatch / Academy cup if applicable
    "TCS",      # Tyler1 Championship Series
    "CLOL",     # Collegiate
    "College",
    "UGP",
    "NEXO",
    "GLL",
    "EBL",
    "ESLOL",
    "LPLOL",
    "HM",
    "NLC",
    "PRM",
    "LVP SL",
    "LFL",
    "UL",
    "PG Nationals",
    "LIT",
    "AL",
    "TCL",
}

# Explicit league-level default rules: league -> (default_tier, region)
# Year-specific overrides are handled below in classify_league_year().
LEAGUE_RULES: dict[str, tuple[str, str]] = {
    # --- Major & Regional Tier 1 ---
    "LCK": ("Tier 1", "KR"),
    "OGN": ("Tier 1", "KR"),
    "Champions": ("Tier 1", "KR"),
    "LPL": ("Tier 1", "CN"),
    "LEC": ("Tier 1", "EMEA"),
    "EU LCS": ("Tier 1", "EMEA"),
    "LCS": ("Tier 1", "NA"),
    "NA LCS": ("Tier 1", "NA"),
    "LTA": ("Tier 1", "Americas"),
    "LTA N": ("Tier 1", "NA"),
    "LTA S": ("Tier 1", "BR/LATAM"),
    "LCP": ("Tier 1", "APAC"),
    "PCS": ("Tier 1", "APAC"),
    "LMS": ("Tier 1", "APAC"),
    "VCS": ("Tier 1", "VN"),
    "CBLOL": ("Tier 1", "BR"),
    "LLA": ("Tier 1", "LATAM"),
    "CLS": ("Tier 1", "LATAM"),
    "LLN": ("Tier 1", "LATAM"),
    "LAN": ("Tier 1", "LATAM"),
    "LAS": ("Exclude", "KR"),       # In ChainCC 2020-2026, LAS = LCK Academy Series (Tier 3 dev series)
    "LJL": ("Tier 1", "JP"),
    "LCL": ("Tier 1", "CIS"),
    "OPL": ("Tier 1", "OCE"),
    "LCO": ("Tier 1", "OCE"),
    "GPL": ("Tier 1", "SEA"),
    "LST": ("Tier 1", "SEA"),
    "SEA": ("Tier 1", "SEA"),
    "TCL": ("Tier 1", "TR"),        # Moved to EMEA ERL (Tier 2) starting 2023 -> overridden below
    # --- Tier 2 (Official Challengers, Academies, 1st-Division ERLs) ---
    "LCKC": ("Tier 2", "KR"),       # LCK Challengers League (2021-2026)
    "LCK CL": ("Tier 2", "KR"),
    "CK": ("Tier 2", "KR"),         # Challengers Korea (2016-2020)
    "LDL": ("Tier 2", "CN"),
    "LSPL": ("Tier 2", "CN"),
    "NACL": ("Tier 2", "NA"),
    "LCSA": ("Tier 2", "NA"),       # LCS Academy (2018-2022)
    "NA Academy": ("Tier 2", "NA"),
    "LCS.A": ("Tier 2", "NA"),
    "NA CS": ("Tier 2", "NA"),
    "NACS": ("Tier 2", "NA"),
    "EU CS": ("Tier 2", "EMEA"),
    "EUCS": ("Tier 2", "EMEA"),
    "EM": ("Tier 2", "EMEA"),       # EMEA Masters
    "EUM": ("Tier 2", "EMEA"),      # EU Masters
    "LFL": ("Tier 2", "EMEA"),      # France ERL
    "LVP SL": ("Tier 2", "EMEA"),   # Spain ERL (SuperLiga)
    "SLO": ("Tier 2", "EMEA"),      # Spain ERL (SuperLiga Orange, 2018-2020)
    "LES": ("Tier 2", "EMEA"),      # Spain ERL (2026 rebrand)
    "SL": ("Tier 2", "EMEA"),
    "PRM": ("Tier 2", "EMEA"),      # DACH ERL (Prime League)
    "NLC": ("Tier 2", "EMEA"),      # Northern Europe ERL
    "UKLC": ("Tier 2", "EMEA"),     # UK ERL (pre-NLC)
    "UL": ("Tier 2", "EMEA"),       # Poland/Baltics ERL (Ultraliga)
    "RL": ("Tier 2", "EMEA"),       # Poland ERL (Rift Legends)
    "LIT": ("Tier 2", "EMEA"),      # Italy ERL (2024+)
    "PGN": ("Tier 2", "EMEA"),      # Italy ERL (PG Nationals)
    "PG Nationals": ("Tier 2", "EMEA"),
    "EBL": ("Tier 2", "EMEA"),      # Balkans ERL
    "GLL": ("Tier 2", "EMEA"),      # Greece/Cyprus ERL
    "HLL": ("Tier 2", "EMEA"),      # Hellenic Legends League
    "LPLOL": ("Tier 2", "EMEA"),    # Portugal ERL
    "HM": ("Tier 2", "EMEA"),       # Czech/Slovak ERL (Hitpoint Masters)
    "AL": ("Tier 2", "EMEA"),       # Arabian League ERL
    "ESLOL": ("Tier 2", "EMEA"),    # Benelux ERL (Elite Series)
    "ROL": ("Tier 2", "EMEA"),      # Benelux ERL (Road of Legends, 2025+)
    "DL": ("Tier 2", "EMEA"),       # Dutch League (pre-Elite Series)
    "BL": ("Tier 2", "EMEA"),       # Belgian League (pre-Elite Series)
    "BM": ("Tier 2", "EMEA"),       # Baltic Masters
    "CBLOLA": ("Tier 2", "BR"),     # CBLOL Academy
    "CD": ("Tier 2", "BR"),         # Circuito Desafiante
    "BRCC": ("Tier 2", "BR"),       # Brazilian Challenger Circuit
    "LRN": ("Tier 2", "LATAM"),     # Liga Regional Norte
    "LRS": ("Tier 2", "LATAM"),     # Liga Regional Sur
    "DDH": ("Tier 2", "LATAM"),     # Division de Honor (Mexico)
    "GL": ("Tier 2", "LATAM"),      # Golden League (Colombia)
    "LHE": ("Tier 2", "LATAM"),     # Liga de Honor Entel (Chile)
    "LMF": ("Tier 2", "LATAM"),     # Liga Master Flow (Argentina)
    "VL": ("Tier 2", "LATAM"),      # Volcano League (Ecuador)
    "SL (LATAM)": ("Tier 2", "LATAM"),  # Stars League (Peru)
    "EL": ("Tier 2", "LATAM"),      # Elements League (Central America)
    "PCL": ("Tier 2", "APAC"),      # Pacific Challengers League
    "ECS": ("Tier 2", "APAC"),      # Elite Challenger Series (LMS)
    "LJLCS": ("Tier 2", "JP"),      # LJL Challenger Series
    "LJLA": ("Tier 2", "JP"),       # LJL Academy
    "LJL.A": ("Tier 2", "JP"),
    "VCSB": ("Tier 2", "VN"),
    "OCS": ("Tier 2", "OCE"),       # Oceanic Challenger Series
    "TAL": ("Tier 2", "TR"),        # Turkish Academy League
    "TPL": ("Tier 2", "TR"),        # Turkish Promotion / Challenger League
    "CISC": ("Tier 2", "CIS"),      # CIS Challenger League
    "ASCI": ("Tier 2", "Asia"),     # Asia Star Challengers Invitational (T2 intl)
    "Asia Master": ("Tier 2", "Asia"),  # Asia Masters (T2 intl)
    "WSCI": ("Tier 2", "INTL"),     # World Star Challengers Invitational (T2 intl)
    # --- International (Tier 1 Global) ---
    "WLDs": ("International", "INTL"),
    "Worlds": ("International", "INTL"),
    "MSI": ("International", "INTL"),
    "FST": ("International", "INTL"),
    "EWC": ("International", "INTL"),
    "MSC": ("International", "INTL"),
    "RR": ("International", "INTL"),
    "IEM": ("International", "INTL"),
    "IWCI": ("International", "INTL"),
    "IWCQ": ("International", "INTL"),
    "ASI": ("International", "INTL"),
    # --- Exclude (Offseason cups, Tier 3 / Div 2, amateur, collegiate, showmatches) ---
    "KeSPA": ("Exclude", "KR"),
    "DCup": ("Exclude", "CN"),
    "NEST": ("Exclude", "CN"),
    "NESO": ("Exclude", "CN"),
    "All-Star": ("Exclude", "INTL"),
    "ASE": ("Exclude", "INTL"),
    "AG": ("Exclude", "INTL"),
    "TCS": ("Exclude", "NA"),       # Tyler1 Championship Series
    "NASG": ("Exclude", "NA"),      # NA Scouting Grounds
    "LFL2": ("Exclude", "EMEA"),    # France Div 2 (Tier 3)
    "HC": ("Exclude", "EMEA"),      # Hitpoint Challengers (Tier 3)
    "NEXO": ("Exclude", "EMEA"),    # Circuito Tormenta / Nexo (Tier 3)
    "NL": ("Exclude", "EMEA"),      # Nexus League / Div 2 (Tier 3)
    "UPL": ("Exclude", "NA"),       # Unified Premier League (Amateur)
    "PGC": ("Exclude", "NA"),       # Proving Grounds Circuit (Amateur)
    "RCL": ("Exclude", "NA"),       # Risen Champions League (Amateur)
    "BIG": ("Exclude", "NA"),       # Amateur
    "CU": ("Exclude", "NA"),        # Amateur
    "EGL": ("Exclude", "NA"),       # Amateur
    "OTBLX": ("Exclude", "EMEA"),   # Open Tour Benelux (Tier 3)
    "PRMP": ("Exclude", "EMEA"),    # Prime League Pokal / Div 2
    "HW": ("Exclude", "EMEA"),      # Hitpoint Winter
    "IC": ("Exclude", "EMEA"),      # Iberian Cup (offseason cup)
    "CT": ("Exclude", "EMEA"),      # Circuito Tormenta (Tier 3)
    "CDF": ("Exclude", "EMEA"),     # Coupe de France (offseason cup)
    "EPL": ("Exclude", "EMEA"),     # European Pro League
    "USP": ("Exclude", "EMEA"),     # Ultraliga Super Puchar (offseason)
    "TSC": ("Exclude", "TR"),       # Turkish offseason cup
    "GLLPA": ("Exclude", "EMEA"),   # GLL Pro-Am
    "UGP": ("Exclude", "NA"),
    "Riot": ("Exclude", "INTL"),
}


def classify_league_year(league: str, year: int) -> tuple[str, str]:
    """Return (tier, region) for a (league, year) pair using historical LoL ecosystem rules."""
    # Year-specific ecosystem transitions:
    # 1. TCL joined the EMEA Regional League (ERL) ecosystem as Tier 2 starting in 2023.
    if league == "TCL":
        return ("Tier 1", "TR") if year <= 2022 else ("Tier 2", "EMEA")
    # 2. LJL & LCO became PCS/LCP sub-regions / Tier 2 feeders in 2024+.
    if league == "LJL":
        return ("Tier 1", "JP") if year <= 2023 else ("Tier 2", "APAC")
    if league == "LCO":
        return ("Tier 1", "OCE") if year <= 2023 else ("Tier 2", "APAC")
    # 3. VCS & PCS merged into LCP in 2025; VCS/PCS in 2025+ are Tier 2 feeders.
    if league in ("VCS", "PCS"):
        return ("Tier 1", "VN" if league == "VCS" else "APAC") if year <= 2024 else ("Tier 2", "APAC")
    # 4. LLA merged into LTA in 2025+.
    if league == "LLA" and year >= 2025:
        return ("Tier 2", "LATAM")

    if league in LEAGUE_RULES:
        return LEAGUE_RULES[league]

    # Exclude promotion/qualifier/open/amateur tournaments by default
    upper = league.upper()
    if any(tok in upper for tok in ("PROMOTION", "QUALIFIER", "OPEN", "CUP", "COLLEGE", "SHOW")):
        return ("Exclude", "Unknown")

    return ("Exclude", "Unknown")


def extract_year(path: Path) -> int | None:
    m = re.search(r"(\d{4})", path.stem)
    return int(m.group(1)) if m else None


def audit_csv_group(con: duckdb.DuckDBPyConnection, files: list[Path], label: str) -> dict[str, Any]:
    """Audit schema consistency and row counts across a list of yearly CSV files."""
    per_file: list[dict[str, Any]] = []
    all_columns: set[str] = set()
    col_lists: dict[str, list[str]] = {}

    for fp in sorted(files):
        year = extract_year(fp)
        rel = con.read_csv(
            str(fp),
            header=True,
            delimiter=",",
            quotechar='"',
            escapechar='"',
            ignore_errors=False,
            sample_size=20480,
        )
        cols = list(rel.columns)
        row_count = rel.count("*").fetchall()[0][0]
        all_columns.update(cols)
        col_lists[fp.name] = cols
        per_file.append(
            {
                "file": fp.name,
                "year": year,
                "rows": int(row_count),
                "num_columns": len(cols),
                "size_mb": round(fp.stat().st_size / (1024 * 1024), 2),
            }
        )

    # Check if all files share identical schemas
    unique_schemas = {tuple(c) for c in col_lists.values()}
    schema_diffs: dict[str, dict[str, list[str]]] = {}
    if len(unique_schemas) > 1:
        ref_cols = set(next(iter(col_lists.values())))
        for fname, cols in col_lists.items():
            cset = set(cols)
            missing = sorted(all_columns - cset)
            extra = sorted(cset - ref_cols)
            if missing or extra:
                schema_diffs[fname] = {"missing_vs_union": missing, "extra_vs_first": extra}

    return {
        "group": label,
        "num_files": len(files),
        "total_rows": sum(f["rows"] for f in per_file),
        "schema_identical_across_years": len(unique_schemas) == 1,
        "union_columns": sorted(all_columns),
        "schema_diffs": schema_diffs,
        "files": per_file,
    }


def compute_null_audit(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Compute per-year null/missing rates for key analytical columns."""
    key_player_cols = [
        "game_id",
        "league",
        "year",
        "split",
        "patch",
        "team_name",
        "opponent_team_name",
        "side",
        "position",
        "playername",
        "champion",
        "result",
        "gamelength",
        "kills",
        "deaths",
        "assists",
        "dpm",
        "damageshare",
        "earned_gpm",
        "earnedgoldshare",
        "cspm",
        "wpm",
        "wcpm",
        "vspm",
        "visionscore",
        "damagetotowers",
        "damagemitigatedperminute",
        "golddiffat10",
        "xpdiffat10",
        "csdiffat10",
        "golddiffat15",
        "xpdiffat15",
        "csdiffat15",
    ]
    null_exprs = ", ".join(
        f"ROUND(100.0 * SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS null_pct_{c}"
        for c in key_player_cols
    )
    query = f"""
        SELECT
            year,
            COUNT(*) AS player_rows,
            COUNT(DISTINCT game_id) AS unique_games,
            {null_exprs}
        FROM raw_players
        GROUP BY year
        ORDER BY year
    """
    return con.execute(query).df()


def audit_join_integrity(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Check join alignment between players and teams CSVs using canonical (game_id, side) keys."""
    stats = con.execute(
        """
        WITH p_keys AS (
            SELECT game_id, side, COUNT(*) AS n_players, COUNT(DISTINCT position) AS n_pos
            FROM raw_players
            GROUP BY game_id, side
        ),
        t_keys AS (
            SELECT game_id, side, COUNT(*) AS n_rows
            FROM raw_teams
            GROUP BY game_id, side
        )
        SELECT
            (SELECT COUNT(*) FROM raw_players) AS total_player_rows,
            (SELECT COUNT(*) FROM raw_teams) AS total_team_rows,
            (SELECT COUNT(DISTINCT game_id) FROM raw_players) AS distinct_player_games,
            (SELECT COUNT(DISTINCT game_id) FROM raw_teams) AS distinct_team_games,
            (SELECT COUNT(*) FROM p_keys LEFT JOIN t_keys USING (game_id, side) WHERE t_keys.game_id IS NULL) AS orphan_player_side_keys,
            (SELECT COUNT(*) FROM t_keys LEFT JOIN p_keys USING (game_id, side) WHERE p_keys.game_id IS NULL) AS orphan_team_side_keys,
            (SELECT COUNT(*) FROM p_keys WHERE n_players != 5 OR n_pos != 5) AS team_games_not_5_distinct_positions,
            (SELECT COUNT(*) FROM t_keys WHERE n_rows > 1) AS duplicate_team_side_keys
        """
    ).fetchone()

    positions = con.execute(
        "SELECT position, COUNT(*) AS n FROM raw_players GROUP BY position ORDER BY n DESC"
    ).fetchall()
    sides = con.execute(
        "SELECT side, COUNT(*) AS n FROM raw_players GROUP BY side ORDER BY n DESC"
    ).fetchall()
    bad_gamelength = con.execute(
        "SELECT COUNT(*) FROM raw_players WHERE gamelength IS NULL OR gamelength <= 0"
    ).fetchone()[0]
    missing_playername = con.execute(
        "SELECT COUNT(*) FROM raw_players WHERE playername IS NULL OR TRIM(playername) = ''"
    ).fetchone()[0]

    return {
        "join_key": "(game_id, side)",
        "total_player_rows": int(stats[0]),
        "total_team_rows": int(stats[1]),
        "distinct_player_games": int(stats[2]),
        "distinct_team_games": int(stats[3]),
        "orphan_player_side_keys": int(stats[4]),
        "orphan_team_side_keys": int(stats[5]),
        "team_games_not_5_distinct_positions": int(stats[6]),
        "duplicate_team_side_keys": int(stats[7]),
        "invalid_gamelength_rows": int(bad_gamelength),
        "missing_playername_rows": int(missing_playername),
        "positions": {str(k): int(v) for k, v in positions},
        "sides": {str(k): int(v) for k, v in sides},
    }


def build_league_year_summary(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Summarize every (league, year) pair in the dataset."""
    df = con.execute(
        """
        SELECT
            league,
            year,
            COUNT(DISTINCT game_id) AS games,
            COUNT(*) AS player_games,
            COUNT(DISTINCT team_name) AS teams,
            COUNT(DISTINCT playername) AS players,
            MIN(date) AS first_date,
            MAX(date) AS last_date,
            ROUND(100.0 * AVG(CASE WHEN golddiffat15 IS NOT NULL THEN 1.0 ELSE 0.0 END), 1) AS pct_has_at15
        FROM raw_players
        GROUP BY league, year
        ORDER BY league, year
        """
    ).df()

    tiers, regions = zip(*[classify_league_year(row.league, int(row.year)) for row in df.itertuples()])
    df["suggested_tier"] = tiers
    df["region"] = regions
    return df


def write_league_tiers_config(
    summary_df: pd.DataFrame,
    config_path: Path,
    *,
    overwrite: bool = False,
) -> tuple[int, int]:
    """Generate or sync config/league_tiers.json. Returns (existing_kept, newly_added)."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    existing_map: dict[str, dict[str, Any]] = {}
    if config_path.exists() and not overwrite:
        with config_path.open("r", encoding="utf-8") as f:
            existing_payload = json.load(f)
        existing_map = existing_payload.get("league_tiers", {})

    merged: dict[str, dict[str, Any]] = {}
    kept = 0
    added = 0

    for league, grp in summary_df.groupby("league", sort=True):
        existing_entry = existing_map.get(league, {})
        existing_years = existing_entry.get("years", existing_entry if isinstance(existing_entry, dict) else {})
        region = existing_entry.get("region", grp["region"].iloc[0])
        years_dict: dict[str, str] = {}

        for row in grp.sort_values("year").itertuples():
            yr = str(int(row.year))
            if not overwrite and yr in existing_years and existing_years[yr] in VALID_TIERS:
                years_dict[yr] = existing_years[yr]
                kept += 1
            else:
                years_dict[yr] = row.suggested_tier
                added += 1

        merged[str(league)] = {
            "region": str(region),
            "years": years_dict,
        }

    payload = {
        "_metadata": {
            "description": "Mapping of (league, year) -> Tier for the LoL 2014-2026 analytics pipeline.",
            "valid_tiers": list(VALID_TIERS),
            "instructions": (
                "Review suggested tiers below and adjust any (league, year) assignment as needed. "
                "Re-running 01_ingest_audit.py preserves your edits unless --overwrite-tiers is passed."
            ),
        },
        "league_tiers": merged,
    }
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)

    return kept, added


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ChainCC CSVs and generate config/league_tiers.json.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument(
        "--overwrite-tiers",
        action="store_true",
        help="Overwrite existing config/league_tiers.json instead of preserving manual edits.",
    )
    args = parser.parse_args()

    player_files = sorted(args.data_dir.glob("chaincc-players-*.csv"))
    team_files = sorted(args.data_dir.glob("chaincc-teams-*.csv"))
    if not player_files or not team_files:
        raise FileNotFoundError(
            f"Expected chaincc-players-*.csv and chaincc-teams-*.csv in {args.data_dir}"
        )

    players_glob = str(args.data_dir / "chaincc-players-*.csv")
    teams_glob = str(args.data_dir / "chaincc-teams-*.csv")
    audit_dir = args.out_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    print(f"Scanning {len(player_files)} player CSVs and {len(team_files)} team CSVs in {args.data_dir}...")

    players_audit = audit_csv_group(con, player_files, "players")
    teams_audit = audit_csv_group(con, team_files, "teams")

    print("Materializing unified players and teams tables in DuckDB...")
    con.execute(
        f"CREATE TEMP TABLE raw_players AS SELECT * FROM read_csv('{players_glob}', {DUCKDB_CSV_OPTS})"
    )
    con.execute(
        f"CREATE TEMP TABLE raw_teams AS SELECT * FROM read_csv('{teams_glob}', {DUCKDB_CSV_OPTS})"
    )

    join_audit = audit_join_integrity(con)
    null_audit_df = compute_null_audit(con)
    league_summary_df = build_league_year_summary(con)

    # Save audit artifacts
    with (audit_dir / "schema_audit.json").open("w", encoding="utf-8") as f:
        json.dump({"players": players_audit, "teams": teams_audit}, f, indent=2)
    with (audit_dir / "join_integrity.json").open("w", encoding="utf-8") as f:
        json.dump(join_audit, f, indent=2)
    null_audit_df.to_csv(audit_dir / "null_audit_by_year.csv", index=False)
    league_summary_df.to_csv(audit_dir / "league_year_summary.csv", index=False)

    config_path = args.config_dir / "league_tiers.json"
    kept, added = write_league_tiers_config(
        league_summary_df, config_path, overwrite=args.overwrite_tiers
    )

    # Print concise summary
    print("\n=== INGEST AUDIT SUMMARY ===")
    print(
        f"Players CSVs: {players_audit['num_files']} files, "
        f"{players_audit['total_rows']:,} rows, "
        f"schema_identical={players_audit['schema_identical_across_years']}"
    )
    print(
        f"Teams CSVs:   {teams_audit['num_files']} files, "
        f"{teams_audit['total_rows']:,} rows, "
        f"schema_identical={teams_audit['schema_identical_across_years']}"
    )
    print(
        f"Join check (game_id, side): {join_audit['distinct_player_games']:,} player games vs "
        f"{join_audit['distinct_team_games']:,} team games | "
        f"orphan_p={join_audit['orphan_player_side_keys']} | "
        f"orphan_t={join_audit['orphan_team_side_keys']} | "
        f"bad_5_pos={join_audit['team_games_not_5_distinct_positions']} | "
        f"dup_t={join_audit['duplicate_team_side_keys']}"
    )
    print(f"Positions:    {join_audit['positions']}")
    print(f"League-Years: {len(league_summary_df)} total pairs across {league_summary_df['league'].nunique()} leagues")
    print("\nTier distribution (suggested):")
    tier_counts = (
        league_summary_df.groupby("suggested_tier")
        .agg(league_years=("league", "count"), games=("games", "sum"), player_games=("player_games", "sum"))
        .reset_index()
    )
    print(tier_counts.to_string(index=False))
    print(f"\nWrote {config_path} (kept={kept}, added={added})")
    print(f"Wrote audit reports to {audit_dir}")


if __name__ == "__main__":
    main()
