# LoL Tier 1 & Tier 2 Player Analytics Pipeline (2014–2026)

Python analytics pipeline to process local ChainCC player and team CSVs (2014–2026), compute separate raw and context-adjusted player metrics, aggregate season, career-by-tier, and Tier 2 ↔ Tier 1 bridge tables, and explore players in self-contained interactive 4-quadrant HTML explorers.

## Project Structure

```text
.
├── config/
│   └── league_tiers.json        # (league, year) -> Tier 1 / Tier 2 / International / Exclude (594 pairs)
├── data/
│   └── processed/               # Parquet, CSV, JSON outputs, audit reports, diagnostics, and HTML plots
│       ├── audit/               # Schema, null-rate, join integrity, and league-year summaries
│       └── plots/               # Standalone interactive Plotly 4-quadrant HTML explorers
├── dataset/                     # Local ChainCC CSVs (chaincc-players-2014..2026.csv, chaincc-teams-2014..2026.csv)
├── src/
│   ├── common.py                # Shared RFC-4180 CSV options, config loader, & .parquet/.csv/.json exporter
│   ├── 01_ingest_audit.py       # Audit schemas/nulls/joins across 2014-2026 and draft config/league_tiers.json
│   ├── 02_build_metrics.py      # Join players+teams+lane opponents; compute raw + separate context-adjusted metrics
│   ├── 03_aggregate.py          # Build player_season_stats, player_career_by_tier, and player_t2_t1_bridge
│   └── 04_plot_quadrant.py      # Generate standalone interactive Plotly 4-quadrant HTML explorers
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Running the Pipeline

```bash
# 1. Audit local CSVs (2014-2026) and generate/sync config/league_tiers.json
.venv/bin/python src/01_ingest_audit.py

# 2. Join players + teams + lane opponents and compute raw + context-adjusted game metrics
.venv/bin/python src/02_build_metrics.py

# 3. Aggregate season, career-by-tier, and Tier 2 <-> Tier 1 bridge tables (.parquet, .csv, .json)
.venv/bin/python src/03_aggregate.py

# 4. Generate standalone interactive 4-quadrant Plotly HTML explorers
.venv/bin/python src/04_plot_quadrant.py --mode career --position all --min-games 30
.venv/bin/python src/04_plot_quadrant.py --mode career --position mid --min-games 30 --color-by trajectory
.venv/bin/python src/04_plot_quadrant.py --mode season --position all --min-games 20
.venv/bin/python src/04_plot_quadrant.py --mode bridge --position all --min-games 20 --bridge-metric dpm_adj_z
.venv/bin/python src/04_plot_quadrant.py --mode bridge --position all --min-games 20 --bridge-metric golddiffat15_adj_z
```

## Outputs (`data/processed/`)

- **`game_metrics.parquet`**: 893,235 player-game rows across 89,335 games (2014–2026; Tier 1, Tier 2, and International).
- **`player_season_stats.{parquet,csv,json}`**: 33,157 rows at `(player_key, year, tier, position)` grain across all years 2014–2026, with cross-tier flags.
- **`player_career_by_tier.{parquet,csv,json}`**: 15,771 rows at `(player_key, tier, position)` grain across 9,870 unique players.
- **`player_t2_t1_bridge.{parquet,csv,json}`**: 2,391 same-role cross-tier pairs comparing Tier 2 vs. Tier 1 side-by-side with `delta_t1_minus_t2_*` columns.
- **`model_diagnostics.{csv,json}`**: Per-`(tier, position, metric)` Ridge $R^2$, RMSE, and Statsmodels OLS numeric summaries.
- **`plots/*.html`**: Self-contained HTML explorers (open directly in any browser; no server needed).

## Interactive 4-Quadrant Explorer Features (`04_plot_quadrant.py`)

- **Three Explorer Views**:
  - `quadrant_season_all.html` — one dot per `(player, year, tier, role)` for comparing individual seasons (e.g. 2025 vs. 2026).
  - `quadrant_career_all.html` / `quadrant_career_mid.html` — full career per `(player, tier, role)`.
  - `quadrant_bridge_*.html` — Tier 2 (X) vs. Tier 1 (Y) translation with separate T2/T1 region & year filters and a live OLS trendline (Pearson $r$, $R^2$, slope).
- **Composable Client-Side Filters**:
  - **Region Shortcuts**: `All Regions`, `Major 4 (KR / CN / EMEA / NA)`, `Top 6 (Major 4 + APAC/LCP + BR/CBLOL)`, `Western (NA / EMEA)`, plus individual regions and a dynamically scoped **League** dropdown.
  - **Tier & Year Controls**: Filter by Tier, `2014–2026` year range, Role, `Tier 1 vs Tier 2` career/year trajectory (`Promoted`, `Demoted/Dropped`, `Cross-Tier Only`, etc.), Color By, and Min Games (down to 10 games embedded).
  - **Metric Presets + Custom X/Y Pickers**: Includes **Pure Laning (`CSD@15_z` vs `XPD@15_z`)**, **Laning vs. Damage**, **Economy vs. Damage Share**, **Laning vs. CS Efficiency**, **Jungle/Support Early `K+A@15 Diff` vs. Vision**, **Early Map Impact (`K+A@15_z` vs `K+A@15 Diff_z`)**, **Vision vs. KP**, **KDA vs. DMG/Gold**, and **Raw Tabulated**.
- **Point Labels & Highlight Focus Mode**:
  - `Point Labels` (`Auto ≤ 60 pts`, `Always On`, `Highlighted Only`) displays `Player (Year)` / `Player (First–Last)` directly on dots.
  - `Highlight Players` uses strict comma-separated exact matching (with optional `*` wildcards like `*apa*`), dims non-highlighted dots, and brings highlighted stars to the front in their group color.
- **Scoped `Export CSV` Button**: Downloads highlighted players (or all filtered rows if none are highlighted) with metadata columns plus only the `raw`, `*_adj`, and `*_adj_z` variants of the 2 currently selected X and Y metrics.

## Key Design Decisions

- **All Years Retained (2014–2026):** Historical 2014–2019 games are preserved in all processed datasets and default plots.
- **No Composite All-in-One Rating:** Every raw tabulated metric (`dpm`, `damageshare`, `earned_gpm`, `cspm`, `dmg_per_gold`, `kp`, `deaths_pm`, `kda`, `vspm`, `golddiffat15`, `xpdiffat15`, `csdiffat15`, `ka_at15`, `ka_diff_at15`) sits alongside its own separate context-adjusted residual (`*_adj`) and within-`(tier, year, position)` standardized z-score (`*_adj_z`).
- **Context Adjustment:** Ridge regression fitted per `(tier, position)` cohort controlling for `year`, `league`, `champion`, `side`, `gamelength`, game pace (`ckpm`), win/loss (`result`), and `earnedgoldshare` (for damage metrics). Early-game `@15` metrics (`golddiffat15`, `xpdiffat15`, `csdiffat15`, `ka_at15`, `ka_diff_at15`) are adjusted strictly for pre-15 context (`year`, `league`, `champion`, `opp_champion`, `side`) to avoid post-treatment leakage.
- **Canonical Lossless Join:** Players, own team, opponent team, and lane opponent join on `(game_id, side)` with zero orphans across all 1,032,130 raw player rows.
- **Editable Tier Config:** Edit `config/league_tiers.json` freely and re-run steps 2–4; re-running `01_ingest_audit.py` preserves manual edits unless `--overwrite-tiers` is passed.
