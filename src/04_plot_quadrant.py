"""Step 4: Self-contained interactive Plotly 4-quadrant Cartesian explorer (2014-2026).

Generates standalone HTML files (no server required) with live, composable client-side filters:
- Metric presets + custom X/Y axis pickers (raw tabulated & separate context-adjusted metrics)
- Region dropdown (including Major 4 shortcut) + dynamic League dropdown
- Tier dropdown (All / Tier 1 + Tier 2 / Tier 1 / Tier 2 / International)
- Year From / Year To dropdowns (2014-2026, defaulting to all years) + Tier 1 vs Tier 2 year/trajectory filter
- Role dropdown, Color-By selector, Min Games filter, and live Player Search / Highlight box
- In `bridge` mode: separate Tier 2 & Tier 1 Region/Year filters + live OLS trendline & Pearson r/R^2

Supports three modes:
- career (default): player_career_by_tier across all 2014-2026 years
- season:           player_season_stats (one row per player-year-tier-role)
- bridge:           player_t2_t1_bridge (Tier 2 vs. Tier 1 translation for cross-tier players)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common import DEFAULT_PROCESSED_DIR

MAJOR_REGIONS = ["KR", "CN", "EMEA", "NA"]
WESTERN_REGIONS = ["NA", "EMEA"]
TOP6_REGIONS = ["KR", "CN", "EMEA", "NA", "APAC", "BR", "BR/LATAM", "Americas"]
REGION_ORDER = ["KR", "CN", "EMEA", "NA", "APAC", "BR", "BR/LATAM", "VN", "LATAM", "TR", "JP", "OCE", "CIS", "SEA", "Asia", "Americas", "INTL"]

PRESETS: list[dict[str, str]] = [
    {
        "label": "Laning vs. Damage (Adjusted: GD@15_adj vs DPM_adj)",
        "x": "golddiffat15_adj",
        "y": "dpm_adj",
        "q1": "Strong Laner + High Damage",
        "q2": "Weak Laner + High Damage",
        "q3": "Weak Laner + Low Damage",
        "q4": "Strong Laner + Low Damage",
    },
    {
        "label": "Economy vs. Damage Share (Adjusted: EGPM_adj vs DMG%_adj)",
        "x": "earned_gpm_adj",
        "y": "damageshare_adj",
        "q1": "High Gold + High Damage Share",
        "q2": "Low Gold + High Damage Share (Efficient)",
        "q3": "Low Gold + Low Damage Share",
        "q4": "High Gold + Low Damage Share",
    },
    {
        "label": "Pure Laning (Z-Scores: CSD@15_z vs XPD@15_z)",
        "x": "csdiffat15_adj_z",
        "y": "xpdiffat15_adj_z",
        "q1": "Dominant Laner (CS + XP Ahead)",
        "q2": "XP Ahead + CS Behind (Skirmish/Kill XP)",
        "q3": "Behind in Lane (CS + XP Deficit)",
        "q4": "CS Ahead + XP Behind (Farm-Heavy / Shared XP)",
    },
    {
        "label": "Laning vs. CS Efficiency (Z-Scores: GD@15_z vs CSPM_z)",
        "x": "golddiffat15_adj_z",
        "y": "cspm_adj_z",
        "q1": "Dominant Laner + High CS",
        "q2": "Passive Laner + High CS (Scaler)",
        "q3": "Behind in Lane + Low CS",
        "q4": "Lane Bully + Low Mid/Late CS",
    },
    {
        "label": "Vision vs. Kill Participation (Adjusted: VSPM_adj vs KP_adj)",
        "x": "vspm_adj",
        "y": "kp_adj",
        "q1": "High Vision + High KP (Map Playmaker)",
        "q2": "Low Vision + High KP (Skirmisher)",
        "q3": "Low Vision + Low KP",
        "q4": "High Vision + Low KP (Vision Control)",
    },
    {
        "label": "Jungle/Support: Early K+A@15 Diff (Adj) vs. Vision (Adj)",
        "x": "ka_diff_at15_adj",
        "y": "vspm_adj",
        "q1": "Early Playmaker + High Vision",
        "q2": "Passive Early + High Vision (Ward Control)",
        "q3": "Low Early Impact + Low Vision",
        "q4": "Early Playmaker + Low Vision (Skirmisher)",
    },
    {
        "label": "Early Map Impact: K+A@15 (Z) vs. K+A@15 Diff (Z)",
        "x": "ka_at15_adj_z",
        "y": "ka_diff_at15_adj_z",
        "q1": "High Early Action + Out-Impacts Counterpart",
        "q2": "Selective Early Action + Out-Impacts Counterpart",
        "q3": "Low Early Action + Out-Impacted",
        "q4": "High Early Action + Out-Impacted (Bloody/Losing)",
    },
    {
        "label": "KDA vs. Damage/Gold (Adjusted: KDA_adj vs DMG/Gold_adj)",
        "x": "kda_adj",
        "y": "dmg_per_gold_adj",
        "q1": "High KDA + High DMG/Gold",
        "q2": "Low KDA + High DMG/Gold (Aggressive)",
        "q3": "Low KDA + Low DMG/Gold",
        "q4": "High KDA + Low DMG/Gold (Safe/Utility)",
    },
    {
        "label": "Raw Tabulated: GD@15 vs DPM (Unadjusted)",
        "x": "golddiffat15",
        "y": "dpm",
        "q1": "Above-Median GD@15 + Above-Median DPM",
        "q2": "Below-Median GD@15 + Above-Median DPM",
        "q3": "Below-Median GD@15 + Below-Median DPM",
        "q4": "Above-Median GD@15 + Below-Median DPM",
    },
]

METRIC_LABELS: dict[str, str] = {
    # Context-adjusted residuals
    "golddiffat15_adj": "GD@15 (Adj)",
    "xpdiffat15_adj": "XPD@15 (Adj)",
    "csdiffat15_adj": "CSD@15 (Adj)",
    "ka_at15_adj": "K+A@15 (Adj)",
    "ka_diff_at15_adj": "K+A@15 Diff (Adj)",
    "dpm_adj": "DPM (Adj)",
    "damageshare_adj": "Damage Share (Adj)",
    "earned_gpm_adj": "Earned GPM (Adj)",
    "cspm_adj": "CS/Min (Adj)",
    "dmg_per_gold_adj": "DMG/Gold (Adj)",
    "kp_adj": "Kill Participation (Adj)",
    "deaths_pm_adj": "Deaths/Min (Adj)",
    "kda_adj": "KDA (Adj)",
    "vspm_adj": "Vision Score/Min (Adj)",
    # Peer-standardized Z-scores
    "golddiffat15_adj_z": "GD@15 (Adj Z)",
    "xpdiffat15_adj_z": "XPD@15 (Adj Z)",
    "csdiffat15_adj_z": "CSD@15 (Adj Z)",
    "ka_at15_adj_z": "K+A@15 (Adj Z)",
    "ka_diff_at15_adj_z": "K+A@15 Diff (Adj Z)",
    "dpm_adj_z": "DPM (Adj Z)",
    "damageshare_adj_z": "Damage Share (Adj Z)",
    "earned_gpm_adj_z": "Earned GPM (Adj Z)",
    "cspm_adj_z": "CS/Min (Adj Z)",
    "dmg_per_gold_adj_z": "DMG/Gold (Adj Z)",
    "kp_adj_z": "Kill Participation (Adj Z)",
    "deaths_pm_adj_z": "Deaths/Min (Adj Z)",
    "kda_adj_z": "KDA (Adj Z)",
    "vspm_adj_z": "Vision Score/Min (Adj Z)",
    # Raw tabulated metrics
    "golddiffat15": "GD@15 (Raw)",
    "xpdiffat15": "XPD@15 (Raw)",
    "csdiffat15": "CSD@15 (Raw)",
    "ka_at15": "K+A@15 (Raw)",
    "ka_diff_at15": "K+A@15 Diff (Raw)",
    "dpm": "DPM (Raw)",
    "damageshare": "Damage Share (Raw)",
    "earned_gpm": "Earned GPM (Raw)",
    "earnedgoldshare": "Earned Gold Share (Raw)",
    "cspm": "CS/Min (Raw)",
    "dmg_per_gold": "DMG/Gold (Raw)",
    "kp": "Kill Participation (Raw)",
    "deaths_pm": "Deaths/Min (Raw)",
    "kda": "KDA (Raw)",
    "vspm": "Vision Score/Min (Raw)",
    "winrate_pct": "Win Rate % (Raw)",
}

BRIDGE_METRICS: list[tuple[str, str]] = [
    ("dpm_adj_z", "DPM (Adj Z-Score)"),
    ("golddiffat15_adj_z", "GD@15 (Adj Z-Score)"),
    ("ka_at15_adj_z", "K+A@15 (Adj Z-Score)"),
    ("ka_diff_at15_adj_z", "K+A@15 Diff (Adj Z-Score)"),
    ("cspm_adj_z", "CS/Min (Adj Z-Score)"),
    ("earned_gpm_adj_z", "Earned GPM (Adj Z-Score)"),
    ("vspm_adj_z", "Vision Score/Min (Adj Z-Score)"),
    ("kda_adj_z", "KDA (Adj Z-Score)"),
    ("csdiffat15_adj_z", "CSD@15 (Adj Z-Score)"),
    ("xpdiffat15_adj_z", "XPD@15 (Adj Z-Score)"),
    ("dpm_adj", "DPM (Adj Residual)"),
    ("golddiffat15_adj", "GD@15 (Adj Residual)"),
    ("csdiffat15_adj", "CSD@15 (Adj Residual)"),
    ("xpdiffat15_adj", "XPD@15 (Adj Residual)"),
    ("ka_at15_adj", "K+A@15 (Adj Residual)"),
    ("ka_diff_at15_adj", "K+A@15 Diff (Adj Residual)"),
    ("earned_gpm_adj", "Earned GPM (Adj Residual)"),
    ("cspm_adj", "CS/Min (Adj Residual)"),
    ("damageshare_adj", "Damage Share (Adj Residual)"),
    ("dmg_per_gold_adj", "DMG/Gold (Adj Residual)"),
    ("kp_adj", "Kill Participation (Adj Residual)"),
    ("deaths_pm_adj", "Deaths/Min (Adj Residual)"),
    ("vspm_adj", "Vision Score/Min (Adj Residual)"),
    ("dpm", "DPM (Raw)"),
    ("golddiffat15", "GD@15 (Raw)"),
    ("ka_at15", "K+A@15 (Raw)"),
    ("ka_diff_at15", "K+A@15 Diff (Raw)"),
    ("cspm", "CS/Min (Raw)"),
    ("winrate", "Win Rate (Raw 0-1)"),
]


def _clean_table_payload(df: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    """Serialize selected columns into compact {cols, rows} arrays (~3x smaller than list of dicts)."""
    use_cols = [c for c in cols if c in df.columns]
    sub = df[use_cols].copy()
    for c in use_cols:
        if pd.api.types.is_float_dtype(sub[c]):
            arr = sub[c].to_numpy(dtype=np.float64)
            arr = np.where(np.isfinite(arr), np.round(arr, 3), np.nan)
            sub[c] = arr

    rows: list[list[Any]] = []
    for tup in sub.itertuples(index=False, name=None):
        row: list[Any] = []
        for v in tup:
            if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v):
                row.append(None)
            elif isinstance(v, (np.integer,)):
                row.append(int(v))
            elif isinstance(v, (np.bool_,)):
                row.append(bool(v))
            elif isinstance(v, (np.floating,)):
                row.append(float(v))
            else:
                row.append(v)
        rows.append(row)
    return {"cols": use_cols, "rows": rows}


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def _ordered_regions(series: pd.Series) -> list[str]:
    present = set(series.dropna().astype(str).unique())
    ordered = [r for r in REGION_ORDER if r in present]
    for r in sorted(present):
        if r not in ordered:
            ordered.append(r)
    return ordered


def render_standard_html(
    df: pd.DataFrame,
    *,
    mode: str,
    init_position: str,
    init_tier: str,
    init_region: str,
    init_year_min: int,
    init_year_max: int,
    init_min_games: int,
    init_color_by: str,
    init_x: str | None,
    init_y: str | None,
    init_cross_tier: bool,
    highlight: list[str],
) -> str:
    """Render a self-contained HTML 4-quadrant explorer for career or season data."""
    keep_cols = [
        "player_key",
        "playername",
        "position",
        "tier",
        "region",
        "primary_league",
        "primary_team",
        "games",
        "games_at15",
        "winrate_pct",
        "unique_champions",
        "top_champions",
        "is_cross_tier",
        "cross_tier_trajectory",
        "career_games_tier1",
        "career_games_tier2",
        "career_games_intl",
        "first_year_tier1",
        "last_year_tier1",
        "first_year_tier2",
        "last_year_tier2",
    ]
    if mode == "season":
        keep_cols += ["year", "played_t1_and_t2_this_year"]
    else:
        keep_cols += ["first_year", "last_year", "seasons_played"]

    keep_cols += list(METRIC_LABELS.keys())
    # Deduplicate preserving order
    keep_cols = list(dict.fromkeys(keep_cols))

    table_payload = _clean_table_payload(df, keep_cols)
    regions = _ordered_regions(df["region"])
    leagues = sorted(df["primary_league"].dropna().astype(str).unique().tolist())

    presets = list(PRESETS)
    if init_x and init_y:
        presets.insert(
            0,
            {
                "label": f"Custom: {METRIC_LABELS.get(init_x, init_x)} vs {METRIC_LABELS.get(init_y, init_y)}",
                "x": init_x,
                "y": init_y,
                "q1": f"High {init_x} + High {init_y}",
                "q2": f"Low {init_x} + High {init_y}",
                "q3": f"Low {init_x} + Low {init_y}",
                "q4": f"High {init_x} + Low {init_y}",
            },
        )

    config = {
        "mode": mode,
        "presets": presets,
        "metricLabels": METRIC_LABELS,
        "regions": regions,
        "majorRegions": MAJOR_REGIONS,
        "westernRegions": WESTERN_REGIONS,
        "top6Regions": TOP6_REGIONS,
        "leagues": leagues,
        "years": list(range(2014, 2027)),
        "init": {
            "position": init_position,
            "tier": init_tier,
            "region": init_region,
            "yearMin": init_year_min,
            "yearMax": init_year_max,
            "minGames": init_min_games,
            "colorBy": init_color_by,
            "x": presets[0]["x"],
            "y": presets[0]["y"],
            "tierYearMode": "cross_tier" if init_cross_tier else "any",
            "highlight": ", ".join(highlight),
        },
    }

    title_mode = "Career by Tier" if mode == "career" else "Season-by-Season"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LoL 4-Quadrant Explorer — {title_mode} (2014–2026)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #2563eb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }}
  header {{
    background: #0f172a;
    color: #f8fafc;
    padding: 10px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  header h1 {{
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    letter-spacing: -0.01em;
  }}
  #summary-pill {{
    font-size: 12px;
    background: rgba(255,255,255,0.12);
    padding: 4px 10px;
    border-radius: 999px;
    color: #e2e8f0;
  }}
  .controls {{
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px 14px;
    align-items: flex-end;
  }}
  .ctrl {{
    display: flex;
    flex-direction: column;
    gap: 3px;
  }}
  .ctrl label {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: var(--muted);
  }}
  .ctrl select, .ctrl input {{
    height: 30px;
    padding: 0 8px;
    font-size: 12.5px;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    background: #fff;
    color: var(--text);
  }}
  .ctrl select:focus, .ctrl input:focus {{
    outline: 2px solid rgba(37,99,235,0.25);
    border-color: var(--accent);
  }}
  .ctrl-row {{
    display: flex;
    align-items: center;
    gap: 4px;
  }}
  .btn {{
    height: 30px;
    padding: 0 11px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    background: #f1f5f9;
    color: var(--text);
    cursor: pointer;
  }}
  .btn:hover {{ background: #e2e8f0; }}
  #chart-wrap {{
    flex: 1;
    min-height: 0;
    padding: 8px 12px 12px;
  }}
  #chart {{
    width: 100%;
    height: 100%;
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 8px;
  }}
</style>
</head>
<body>
<header>
  <h1>LoL Tier 1 &amp; Tier 2 4-Quadrant Explorer — {title_mode} (2014–2026)</h1>
  <div id="summary-pill">Loading...</div>
</header>

<section class="controls">
  <div class="ctrl">
    <label for="sel-preset">Metric Preset</label>
    <select id="sel-preset" style="min-width: 245px;"></select>
  </div>
  <div class="ctrl">
    <label for="sel-x">X-Axis</label>
    <select id="sel-x"></select>
  </div>
  <div class="ctrl">
    <label for="sel-y">Y-Axis</label>
    <select id="sel-y"></select>
  </div>
  <div class="ctrl">
    <label for="sel-tier">Tier</label>
    <select id="sel-tier">
      <option value="all">All Tiers</option>
      <option value="t1_t2">Tier 1 + Tier 2</option>
      <option value="Tier 1">Tier 1 Only</option>
      <option value="Tier 2">Tier 2 Only</option>
      <option value="International">International Only</option>
    </select>
  </div>
  <div class="ctrl">
    <label for="sel-region">Region</label>
    <select id="sel-region"></select>
  </div>
  <div class="ctrl">
    <label for="sel-league">League</label>
    <select id="sel-league" style="min-width: 110px;"></select>
  </div>
  <div class="ctrl">
    <label for="sel-pos">Role</label>
    <select id="sel-pos">
      <option value="all">All Roles</option>
      <option value="top">TOP</option>
      <option value="jng">JNG</option>
      <option value="mid">MID</option>
      <option value="bot">BOT</option>
      <option value="sup">SUP</option>
    </select>
  </div>
  <div class="ctrl">
    <label>Years (2014–2026)</label>
    <div class="ctrl-row">
      <select id="sel-yr-min"></select>
      <span style="font-size:12px;color:#64748b;">–</span>
      <select id="sel-yr-max"></select>
    </div>
  </div>
  <div class="ctrl">
    <label for="sel-tier-yr">Tier 1 vs Tier 2 Filter</label>
    <select id="sel-tier-yr">
      <option value="any">All Players (in selected years)</option>
      <option value="t1_in_yrs">Active in Tier 1 (selected years)</option>
      <option value="t2_in_yrs">Active in Tier 2 (selected years)</option>
      <option value="cross_tier">Cross-Tier Only (Both T1 &amp; T2)</option>
      <option value="promoted">Promoted (Tier 2 → Tier 1)</option>
      <option value="demoted">Demoted/Dropped (Tier 1 → Tier 2)</option>
      <option value="t1_only">Tier 1 Career Only</option>
      <option value="t2_only">Tier 2 Career Only</option>
    </select>
  </div>
  <div class="ctrl">
    <label for="sel-color">Color By</label>
    <select id="sel-color">
      <option value="tier">Tier</option>
      <option value="cross_tier_trajectory">Cross-Tier Trajectory</option>
      <option value="region">Region</option>
      <option value="position">Role</option>
    </select>
  </div>
  <div class="ctrl">
    <label for="sel-labels">Point Labels</label>
    <select id="sel-labels">
      <option value="auto">Auto (≤ 60 pts)</option>
      <option value="all">Always On</option>
      <option value="hl">Highlighted Only</option>
    </select>
  </div>
  <div class="ctrl">
    <label for="inp-mingames">Min Games</label>
    <input id="inp-mingames" type="number" min="1" max="500" step="5" style="width: 72px;" />
  </div>
  <div class="ctrl">
    <label for="inp-hl">Highlight Players (comma-sep)</label>
    <input id="inp-hl" type="text" placeholder="e.g. Faker, Chovy, Caliste" style="width: 190px;" />
  </div>
  <div class="ctrl">
    <label>&nbsp;</label>
    <div class="ctrl-row">
      <button class="btn" id="btn-reset" type="button">Reset</button>
      <button class="btn" id="btn-export" type="button" title="Download highlighted players (or all filtered rows if none highlighted)">Export CSV</button>
    </div>
  </div>
</section>

<div id="chart-wrap">
  <div id="chart"></div>
</div>

<script>
const CFG = {_safe_json(config)};
const _TBL = {_safe_json(table_payload)};
const DATA = _TBL.rows.map(row => {{
  const obj = {{}};
  for (let i = 0; i < _TBL.cols.length; i++) obj[_TBL.cols[i]] = row[i];
  return obj;
}});

const PALETTES = {{
  tier: {{
    "Tier 1": "#2563eb",
    "Tier 2": "#ea580c",
    "International": "#9333ea"
  }},
  cross_tier_trajectory: {{
    "Tier 2 -> Tier 1 (Promoted)": "#16a34a",
    "Tier 1 -> Tier 2 (Demoted/Dropped)": "#dc2626",
    "Tier 1 Only": "#2563eb",
    "Tier 2 Only": "#f59e0b",
    "International Only": "#9333ea"
  }},
  position: {{
    top: "#dc2626",
    jng: "#16a34a",
    mid: "#2563eb",
    bot: "#ea580c",
    sup: "#9333ea"
  }},
  region: {{
    KR: "#2563eb", CN: "#dc2626", EMEA: "#16a34a", NA: "#f59e0b",
    APAC: "#0891b2", VN: "#db2777", BR: "#65a30d", LATAM: "#9333ea",
    TR: "#e11d48", JP: "#4f46e5", OCE: "#0d9488", CIS: "#64748b",
    INTL: "#7c3aed"
  }}
}};
const FALLBACK_COLORS = ["#2563eb","#ea580c","#16a34a","#9333ea","#dc2626","#0891b2","#ca8a04","#db2777","#4f46e5","#0d9488","#64748b"];

const el = id => document.getElementById(id);

function fmt(v, digits=2, suffix="", signed=false) {{
  if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
  const s = Number(v).toFixed(digits);
  return (signed && v > 0 ? "+" : "") + s + suffix;
}}

function median(arr) {{
  const v = arr.filter(x => x !== null && x !== undefined && Number.isFinite(x)).sort((a,b) => a - b);
  if (!v.length) return 0;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}}

function buildHover(r) {{
  const span = CFG.mode === "season" ? `${{r.year}}` : `${{r.first_year}}–${{r.last_year}}`;
  const dmgPct = r.damageshare !== null ? fmt(r.damageshare * 100, 1, "%") : "N/A";
  const t1Span = r.first_year_tier1 ? `${{r.first_year_tier1}}–${{r.last_year_tier1}}` : "—";
  const t2Span = r.first_year_tier2 ? `${{r.first_year_tier2}}–${{r.last_year_tier2}}` : "—";
  return (
    `<b>${{r.playername}}</b> (${{String(r.position).toUpperCase()}} | ${{r.tier}} | ${{span}})<br>` +
    `League: ${{r.primary_league}} (${{r.region}}) | Team: ${{r.primary_team}}<br>` +
    `Games: ${{r.games}} (WR: ${{fmt(r.winrate_pct, 1, "%")}}, @15 n=${{r.games_at15}})<br>` +
    `Trajectory: ${{r.cross_tier_trajectory}}<br>` +
    `Career Years — T1: ${{t1Span}} (${{r.career_games_tier1}}g) | T2: ${{t2Span}} (${{r.career_games_tier2}}g) | Intl: ${{r.career_games_intl}}g<br>` +
    `<b>Raw:</b> DPM ${{fmt(r.dpm,0)}} | DMG% ${{dmgPct}} | EGPM ${{fmt(r.earned_gpm,0)}} | CSPM ${{fmt(r.cspm,2)}} | GD@15 ${{fmt(r.golddiffat15,0,"",true)}} | K+A@15 ${{fmt(r.ka_at15,2)}} (Diff ${{fmt(r.ka_diff_at15,2,"",true)}}) | KDA ${{fmt(r.kda,2)}} | VSPM ${{fmt(r.vspm,2)}}<br>` +
    `<b>Adj:</b> DPM ${{fmt(r.dpm_adj,1,"",true)}} (z ${{fmt(r.dpm_adj_z,2,"",true)}}) | GD@15 ${{fmt(r.golddiffat15_adj,0,"",true)}} | K+A@15 ${{fmt(r.ka_at15_adj,2,"",true)}} (z ${{fmt(r.ka_at15_adj_z,2,"",true)}}) | K+A Diff@15 ${{fmt(r.ka_diff_at15_adj,2,"",true)}} (z ${{fmt(r.ka_diff_at15_adj_z,2,"",true)}}) | VSPM ${{fmt(r.vspm_adj,2,"",true)}}<br>` +
    `Top Champs (${{r.unique_champions}} unique): ${{r.top_champions || ""}}`
  );
}}

function populateStaticControls() {{
  // Presets
  const selPreset = el("sel-preset");
  CFG.presets.forEach((p, idx) => {{
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.label;
    selPreset.appendChild(opt);
  }});
  const customOpt = document.createElement("option");
  customOpt.value = "custom";
  customOpt.textContent = "— Custom X / Y Selection —";
  selPreset.appendChild(customOpt);

  // X & Y metric dropdowns
  [el("sel-x"), el("sel-y")].forEach(sel => {{
    Object.entries(CFG.metricLabels).forEach(([k, lbl]) => {{
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = lbl;
      sel.appendChild(opt);
    }});
  }});

  // Region dropdown
  const selReg = el("sel-region");
  selReg.innerHTML =
    `<option value="all">All Regions</option>` +
    `<option value="major4">Major 4 (KR / CN / EMEA / NA)</option>` +
    `<option value="top6">Top 6 (Major 4 + APAC/LCP + BR/CBLOL)</option>` +
    `<option value="western">Western (NA / EMEA)</option>`;
  CFG.regions.forEach(reg => {{
    const opt = document.createElement("option");
    opt.value = reg;
    opt.textContent = reg;
    selReg.appendChild(opt);
  }});

  // Years
  [el("sel-yr-min"), el("sel-yr-max")].forEach(sel => {{
    CFG.years.forEach(y => {{
      const opt = document.createElement("option");
      opt.value = String(y);
      opt.textContent = String(y);
      sel.appendChild(opt);
    }});
  }});
}}

function matchesRegion(regFilter, regionVal) {{
  if (regFilter === "all") return true;
  if (regFilter === "major4") return CFG.majorRegions.includes(regionVal);
  if (regFilter === "top6") return CFG.top6Regions.includes(regionVal);
  if (regFilter === "western") return CFG.westernRegions.includes(regionVal);
  return regionVal === regFilter;
}}

function refreshLeagueDropdown() {{
  const tier = el("sel-tier").value;
  const reg = el("sel-region").value;
  const prev = el("sel-league").value || "all";
  const leagueSet = new Set();
  for (const r of DATA) {{
    if (tier === "t1_t2" && r.tier !== "Tier 1" && r.tier !== "Tier 2") continue;
    if (tier !== "all" && tier !== "t1_t2" && r.tier !== tier) continue;
    if (!matchesRegion(reg, r.region)) continue;
    if (r.primary_league) leagueSet.add(r.primary_league);
  }}
  const sel = el("sel-league");
  sel.innerHTML = `<option value="all">All Leagues (${{leagueSet.size}})</option>`;
  Array.from(leagueSet).sort().forEach(lg => {{
    const opt = document.createElement("option");
    opt.value = lg;
    opt.textContent = lg;
    sel.appendChild(opt);
  }});
  sel.value = leagueSet.has(prev) ? prev : "all";
}}

function applyInitialState() {{
  el("sel-preset").value = "0";
  el("sel-x").value = CFG.init.x;
  el("sel-y").value = CFG.init.y;
  el("sel-tier").value = CFG.init.tier;
  el("sel-region").value = CFG.init.region;
  el("sel-pos").value = CFG.init.position;
  el("sel-yr-min").value = String(CFG.init.yearMin);
  el("sel-yr-max").value = String(CFG.init.yearMax);
  el("sel-tier-yr").value = CFG.init.tierYearMode;
  el("sel-color").value = CFG.init.colorBy === "trajectory" ? "cross_tier_trajectory" : CFG.init.colorBy;
  el("sel-labels").value = "auto";
  el("inp-mingames").value = String(CFG.init.minGames);
  el("inp-hl").value = CFG.init.highlight;
  refreshLeagueDropdown();
}}

function updatePlot() {{
  const xCol = el("sel-x").value;
  const yCol = el("sel-y").value;
  const tier = el("sel-tier").value;
  const reg = el("sel-region").value;
  const league = el("sel-league").value;
  const pos = el("sel-pos").value;
  let yrMin = parseInt(el("sel-yr-min").value, 10);
  let yrMax = parseInt(el("sel-yr-max").value, 10);
  if (yrMin > yrMax) {{ const t = yrMin; yrMin = yrMax; yrMax = t; }}
  const tierYrMode = el("sel-tier-yr").value;
  const colorBy = el("sel-color").value;
  const labelMode = el("sel-labels").value;
  const minGames = Math.max(1, parseInt(el("inp-mingames").value || "1", 10));
  const hlTerms = el("inp-hl").value.split(",").map(s => s.trim().toLowerCase()).filter(Boolean);

  const filtered = [];
  for (const r of DATA) {{
    if (r.games < minGames) continue;
    if (r[xCol] === null || r[yCol] === null) continue;
    if (tier === "t1_t2" && r.tier !== "Tier 1" && r.tier !== "Tier 2") continue;
    if (tier !== "all" && tier !== "t1_t2" && r.tier !== tier) continue;
    if (!matchesRegion(reg, r.region)) continue;
    if (league !== "all" && r.primary_league !== league) continue;
    if (pos !== "all" && r.position !== pos) continue;

    // Year range filter
    if (CFG.mode === "season") {{
      if (r.year < yrMin || r.year > yrMax) continue;
    }} else {{
      if (r.last_year < yrMin || r.first_year > yrMax) continue;
    }}

    // Tier 1 vs Tier 2 year / trajectory filter
    if (tierYrMode === "t1_in_yrs") {{
      if (!r.first_year_tier1 || r.last_year_tier1 < yrMin || r.first_year_tier1 > yrMax) continue;
    }} else if (tierYrMode === "t2_in_yrs") {{
      if (!r.first_year_tier2 || r.last_year_tier2 < yrMin || r.first_year_tier2 > yrMax) continue;
    }} else if (tierYrMode === "cross_tier") {{
      if (!r.is_cross_tier) continue;
    }} else if (tierYrMode === "promoted") {{
      if (r.cross_tier_trajectory !== "Tier 2 -> Tier 1 (Promoted)") continue;
    }} else if (tierYrMode === "demoted") {{
      if (r.cross_tier_trajectory !== "Tier 1 -> Tier 2 (Demoted/Dropped)") continue;
    }} else if (tierYrMode === "t1_only") {{
      if (r.cross_tier_trajectory !== "Tier 1 Only") continue;
    }} else if (tierYrMode === "t2_only") {{
      if (r.cross_tier_trajectory !== "Tier 2 Only") continue;
    }}

    filtered.push(r);
  }}

  const xRef = (xCol.endsWith("_adj") || xCol.endsWith("_adj_z")) ? 0 : median(filtered.map(r => r[xCol]));
  const yRef = (yCol.endsWith("_adj") || yCol.endsWith("_adj_z")) ? 0 : median(filtered.map(r => r[yCol]));

  // Group into traces
  const groups = new Map();
  for (const r of filtered) {{
    const g = String(r[colorBy] || "Other");
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(r);
  }}

  const pal = PALETTES[colorBy] || {{}};
  const orderedKeys = Object.keys(pal).filter(k => groups.has(k));
  Array.from(groups.keys()).sort().forEach(k => {{ if (!orderedKeys.includes(k)) orderedKeys.push(k); }});

  const matchesHl = (pk, term) => {{
    if (!term.includes("*")) return pk === term;
    const parts = term.split("*");
    if (!pk.startsWith(parts[0]) || !pk.endsWith(parts[parts.length - 1])) return false;
    let pos = 0;
    for (const part of parts) {{
      const idx = pk.indexOf(part, pos);
      if (idx === -1) return false;
      pos = idx + part.length;
    }}
    return true;
  }};

  const hlSet = new Set();
  const hlRows = [];
  if (hlTerms.length) {{
    for (const r of filtered) {{
      const pk = String(r.player_key || "");
      if (hlTerms.some(t => matchesHl(pk, t))) {{
        hlSet.add(r);
        hlRows.push(r);
      }}
    }}
  }}

  const hasHl = hlRows.length > 0;
  const showBgLabels = labelMode === "all" || (!hasHl && labelMode === "auto" && filtered.length <= 60);
  const useSvg = showBgLabels || filtered.length <= 150;
  const multiTier = new Set(filtered.map(r => r.tier)).size > 1;
  const shortTier = t => t === "Tier 1" ? "T1" : (t === "Tier 2" ? "T2" : "Intl");
  const pointLabel = r => {{
    const yr = CFG.mode === "season"
      ? `${{r.year}}`
      : (r.first_year === r.last_year ? `${{r.first_year}}` : `${{r.first_year}}–${{r.last_year}}`);
    return multiTier ? `${{r.playername}} (${{yr}}, ${{shortTier(r.tier)}})` : `${{r.playername}} (${{yr}})`;
  }};

  const colorMap = new Map();
  orderedKeys.forEach((g, idx) => {{
    colorMap.set(g, pal[g] || FALLBACK_COLORS[idx % FALLBACK_COLORS.length]);
  }});

  const traces = orderedKeys.map(g => {{
    const allRows = groups.get(g);
    const rows = hasHl ? allRows.filter(r => !hlSet.has(r)) : allRows;
    const col = colorMap.get(g);
    const trace = {{
      type: useSvg ? "scatter" : "scattergl",
      mode: showBgLabels ? "markers+text" : "markers",
      name: `${{g}} (n=${{allRows.length.toLocaleString()}})`,
      x: rows.map(r => r[xCol]),
      y: rows.map(r => r[yCol]),
      hovertext: rows.map(buildHover),
      hoverinfo: "text",
      marker: {{
        color: col,
        size: rows.map(r => Math.min(22, Math.max(5.5, Math.sqrt(r.games) * 1.55))),
        opacity: hasHl ? 0.14 : 0.75,
        line: {{ width: hasHl ? 0.4 : 0.6, color: hasHl ? "rgba(15,23,42,0.12)" : "rgba(15,23,42,0.45)" }}
      }}
    }};
    if (showBgLabels) {{
      trace.text = rows.map(pointLabel);
      trace.textposition = "top center";
      trace.textfont = {{ size: 10.5, color: hasHl ? "rgba(30,41,59,0.28)" : "#1e293b" }};
    }}
    return trace;
  }});

  // Highlighted players overlay — rendered last in SVG so they always sit cleanly on top
  if (hasHl) {{
    traces.push({{
      type: "scatter",
      mode: "markers+text",
      name: `Highlighted (${{hlRows.length}})`,
      x: hlRows.map(r => r[xCol]),
      y: hlRows.map(r => r[yCol]),
      text: hlRows.map(r => `<b>${{pointLabel(r)}}</b>`),
      textposition: "top center",
      textfont: {{ size: 11.5, color: "#0f172a" }},
      hovertext: hlRows.map(buildHover),
      hoverinfo: "text",
      marker: {{
        color: hlRows.map(r => colorMap.get(String(r[colorBy] || "Other")) || "#facc15"),
        size: hlRows.map(r => Math.max(13, Math.min(24, Math.sqrt(r.games) * 1.75))),
        symbol: "star",
        opacity: 1.0,
        line: {{ width: 1.8, color: "#0f172a" }}
      }}
    }});
  }}

  const xLbl = CFG.metricLabels[xCol] || xCol;
  const yLbl = CFG.metricLabels[yCol] || yCol;
  const presetIdx = el("sel-preset").value;
  const activePreset = presetIdx !== "custom" ? CFG.presets[parseInt(presetIdx, 10)] : null;
  const q1 = activePreset ? activePreset.q1 : `High ${{xLbl}} + High ${{yLbl}}`;
  const q2 = activePreset ? activePreset.q2 : `Low ${{xLbl}} + High ${{yLbl}}`;
  const q3 = activePreset ? activePreset.q3 : `Low ${{xLbl}} + Low ${{yLbl}}`;
  const q4 = activePreset ? activePreset.q4 : `High ${{xLbl}} + Low ${{yLbl}}`;

  const annotStyle = {{
    xref: "paper", yref: "paper", showarrow: false,
    font: {{ size: 11, color: "rgba(71,85,105,0.9)" }},
    bgcolor: "rgba(255,255,255,0.72)", borderpad: 3
  }};

  const layout = {{
    template: "plotly_white",
    margin: {{ l: 68, r: 28, t: 44, b: 56 }},
    xaxis: {{ title: xLbl, zeroline: false, gridcolor: "rgba(148,163,184,0.22)" }},
    yaxis: {{ title: yLbl, zeroline: false, gridcolor: "rgba(148,163,184,0.22)" }},
    hovermode: "closest",
    legend: {{ orientation: "h", yanchor: "bottom", y: 1.01, xanchor: "right", x: 1.0 }},
    shapes: [
      {{ type: "line", x0: xRef, x1: xRef, y0: 0, y1: 1, xref: "x", yref: "paper", line: {{ color: "#475569", width: 1.5, dash: "dash" }} }},
      {{ type: "line", x0: 0, x1: 1, y0: yRef, y1: yRef, xref: "paper", yref: "y", line: {{ color: "#475569", width: 1.5, dash: "dash" }} }}
    ],
    annotations: [
      {{ ...annotStyle, x: 0.99, y: 0.99, xanchor: "right", yanchor: "top", text: `Q1: ${{q1}}` }},
      {{ ...annotStyle, x: 0.01, y: 0.99, xanchor: "left", yanchor: "top", text: `Q2: ${{q2}}` }},
      {{ ...annotStyle, x: 0.01, y: 0.01, xanchor: "left", yanchor: "bottom", text: `Q3: ${{q3}}` }},
      {{ ...annotStyle, x: 0.99, y: 0.01, xanchor: "right", yanchor: "bottom", text: `Q4: ${{q4}}` }}
    ]
  }};

  Plotly.react("chart", traces, layout, {{ responsive: true, displaylogo: false }});
  window.__exportRows = hasHl ? hlRows : filtered;
  window.__exportLabel = hasHl ? "highlighted" : "filtered";
  el("btn-export").textContent = hasHl ? `Export CSV (${{hlRows.length}})` : `Export CSV (${{filtered.length}})`;
  el("summary-pill").textContent = `Showing ${{filtered.length.toLocaleString()}} rows | Years ${{yrMin}}–${{yrMax}} | Ref X=${{fmt(xRef,2)}}, Y=${{fmt(yRef,2)}}`;
}}

function getExportCols() {{
  const metaCols = _TBL.cols.filter(c => !(c in CFG.metricLabels));
  const baseOf = c => c.replace(/_adj_z$/, "").replace(/_adj$/, "");
  const xBase = baseOf(el("sel-x").value);
  const yBase = baseOf(el("sel-y").value);
  const metricCols = [];
  for (const b of [xBase, yBase]) {{
    for (const c of [b, `${{b}}_adj`, `${{b}}_adj_z`]) {{
      if (_TBL.cols.includes(c) && !metricCols.includes(c)) metricCols.push(c);
    }}
  }}
  return [...metaCols, ...metricCols];
}}

function downloadCsv(rows, filename) {{
  if (!rows || !rows.length) return;
  const cols = getExportCols();
  const esc = v => {{
    if (v === null || v === undefined) return "";
    const s = String(v);
    return (s.includes(",") || s.includes('"') || s.includes("\\n")) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }};
  const lines = [cols.join(",")];
  for (const r of rows) lines.push(cols.map(c => esc(r[c])).join(","));
  const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}}

populateStaticControls();
applyInitialState();
updatePlot();

el("sel-preset").addEventListener("change", () => {{
  const v = el("sel-preset").value;
  if (v !== "custom") {{
    const p = CFG.presets[parseInt(v, 10)];
    el("sel-x").value = p.x;
    el("sel-y").value = p.y;
  }}
  updatePlot();
}});
["sel-x", "sel-y"].forEach(id => el(id).addEventListener("change", () => {{
  el("sel-preset").value = "custom";
  updatePlot();
}}));
["sel-tier", "sel-region"].forEach(id => el(id).addEventListener("change", () => {{
  refreshLeagueDropdown();
  updatePlot();
}}));
["sel-league", "sel-pos", "sel-yr-min", "sel-yr-max", "sel-tier-yr", "sel-color", "sel-labels", "inp-mingames"].forEach(id =>
  el(id).addEventListener("change", updatePlot)
);
let hlTimer = null;
el("inp-hl").addEventListener("input", () => {{
  clearTimeout(hlTimer);
  hlTimer = setTimeout(updatePlot, 180);
}});
el("btn-reset").addEventListener("click", () => {{
  applyInitialState();
  updatePlot();
}});
el("btn-export").addEventListener("click", () => {{
  downloadCsv(window.__exportRows, `lol_${{CFG.mode}}_${{window.__exportLabel}}.csv`);
}});
</script>
</body>
</html>
"""


def render_bridge_html(
    bridge_df: pd.DataFrame,
    *,
    init_metric: str,
    init_position: str,
    init_min_games: int,
    highlight: list[str],
) -> str:
    """Render a self-contained HTML Tier 2 -> Tier 1 translation explorer with separate T2/T1 Region & Year filters."""
    metric_keys = [m for m, _ in BRIDGE_METRICS]
    keep_cols = [
        "player_key",
        "playername",
        "position",
        "cross_tier_trajectory",
        "games_t2",
        "games_t1",
        "first_year_t2",
        "last_year_t2",
        "first_year_t1",
        "last_year_t1",
        "primary_league_t2",
        "primary_league_t1",
        "region_t2",
        "region_t1",
    ]
    for m in metric_keys:
        keep_cols.extend([f"{m}_t2", f"{m}_t1"])
    keep_cols = list(dict.fromkeys(keep_cols))

    table_payload = _clean_table_payload(bridge_df, keep_cols)
    t2_regions = _ordered_regions(bridge_df["region_t2"])
    t1_regions = _ordered_regions(bridge_df["region_t1"])

    config = {
        "metrics": BRIDGE_METRICS,
        "t2Regions": t2_regions,
        "t1Regions": t1_regions,
        "majorRegions": MAJOR_REGIONS,
        "westernRegions": WESTERN_REGIONS,
        "top6Regions": TOP6_REGIONS,
        "years": list(range(2014, 2027)),
        "init": {
            "metric": init_metric if init_metric in metric_keys else "dpm_adj_z",
            "position": init_position,
            "minGamesT2": init_min_games,
            "minGamesT1": init_min_games,
            "highlight": ", ".join(highlight),
        },
    }

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LoL Tier 2 → Tier 1 Translation Explorer (2014–2026)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; --accent:#2563eb; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; overflow:hidden; }}
  header {{ background:#0f172a; color:#f8fafc; padding:10px 18px; display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }}
  header h1 {{ margin:0; font-size:16px; font-weight:600; }}
  #summary-pill {{ font-size:12px; background:rgba(255,255,255,0.12); padding:4px 10px; border-radius:999px; color:#e2e8f0; }}
  .controls {{ background:var(--card); border-bottom:1px solid var(--border); padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px 14px; align-items:flex-end; }}
  .ctrl {{ display:flex; flex-direction:column; gap:3px; }}
  .ctrl label {{ font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:0.03em; color:var(--muted); }}
  .ctrl select, .ctrl input {{ height:30px; padding:0 8px; font-size:12.5px; border:1px solid #cbd5e1; border-radius:6px; background:#fff; color:var(--text); }}
  .ctrl-row {{ display:flex; align-items:center; gap:4px; }}
  .btn {{ height:30px; padding:0 11px; font-size:12px; font-weight:600; border:1px solid #cbd5e1; border-radius:6px; background:#f1f5f9; cursor:pointer; }}
  .btn:hover {{ background:#e2e8f0; }}
  #chart-wrap {{ flex:1; min-height:0; padding:8px 12px 12px; }}
  #chart {{ width:100%; height:100%; background:#fff; border:1px solid var(--border); border-radius:8px; }}
</style>
</head>
<body>
<header>
  <h1>LoL Tier 2 → Tier 1 Translation Explorer (2014–2026)</h1>
  <div id="summary-pill">Loading...</div>
</header>

<section class="controls">
  <div class="ctrl">
    <label for="sel-metric">Metric (T2 X vs T1 Y)</label>
    <select id="sel-metric" style="min-width:190px;"></select>
  </div>
  <div class="ctrl">
    <label for="sel-t2-reg">Tier 2 Region</label>
    <select id="sel-t2-reg"></select>
  </div>
  <div class="ctrl">
    <label for="sel-t1-reg">Tier 1 Region</label>
    <select id="sel-t1-reg"></select>
  </div>
  <div class="ctrl">
    <label>Tier 2 Years</label>
    <div class="ctrl-row">
      <select id="sel-t2-yr-min"></select><span>–</span><select id="sel-t2-yr-max"></select>
    </div>
  </div>
  <div class="ctrl">
    <label>Tier 1 Years</label>
    <div class="ctrl-row">
      <select id="sel-t1-yr-min"></select><span>–</span><select id="sel-t1-yr-max"></select>
    </div>
  </div>
  <div class="ctrl">
    <label for="sel-pos">Role</label>
    <select id="sel-pos">
      <option value="all">All Roles</option>
      <option value="top">TOP</option>
      <option value="jng">JNG</option>
      <option value="mid">MID</option>
      <option value="bot">BOT</option>
      <option value="sup">SUP</option>
    </select>
  </div>
  <div class="ctrl">
    <label for="sel-traj">Trajectory</label>
    <select id="sel-traj">
      <option value="all">All Cross-Tier</option>
      <option value="Tier 2 -> Tier 1 (Promoted)">Promoted (T2 → T1)</option>
      <option value="Tier 1 -> Tier 2 (Demoted/Dropped)">Demoted (T1 → T2)</option>
    </select>
  </div>
  <div class="ctrl">
    <label for="sel-color">Color By</label>
    <select id="sel-color">
      <option value="cross_tier_trajectory">Trajectory</option>
      <option value="region_t2">Tier 2 Region</option>
      <option value="region_t1">Tier 1 Region</option>
      <option value="position">Role</option>
    </select>
  </div>
  <div class="ctrl">
    <label for="sel-labels">Point Labels</label>
    <select id="sel-labels">
      <option value="auto">Auto (≤ 60 pts)</option>
      <option value="all">Always On</option>
      <option value="hl">Highlighted Only</option>
    </select>
  </div>
  <div class="ctrl">
    <label>Min Games (T2 / T1)</label>
    <div class="ctrl-row">
      <input id="inp-min-t2" type="number" min="1" max="300" step="5" style="width:60px;" />
      <input id="inp-min-t1" type="number" min="1" max="300" step="5" style="width:60px;" />
    </div>
  </div>
  <div class="ctrl">
    <label for="inp-hl">Highlight Players</label>
    <input id="inp-hl" type="text" placeholder="e.g. Chovy, Peyz, Caps" style="width:175px;" />
  </div>
  <div class="ctrl">
    <label>&nbsp;</label>
    <div class="ctrl-row">
      <button class="btn" id="btn-reset" type="button">Reset</button>
      <button class="btn" id="btn-export" type="button" title="Download highlighted players (or all filtered rows if none highlighted)">Export CSV</button>
    </div>
  </div>
</section>

<div id="chart-wrap"><div id="chart"></div></div>

<script>
const CFG = {_safe_json(config)};
const _TBL = {_safe_json(table_payload)};
const DATA = _TBL.rows.map(row => {{
  const obj = {{}};
  for (let i = 0; i < _TBL.cols.length; i++) obj[_TBL.cols[i]] = row[i];
  return obj;
}});

const PALETTES = {{
  cross_tier_trajectory: {{
    "Tier 2 -> Tier 1 (Promoted)": "#16a34a",
    "Tier 1 -> Tier 2 (Demoted/Dropped)": "#dc2626"
  }},
  position: {{ top:"#dc2626", jng:"#16a34a", mid:"#2563eb", bot:"#ea580c", sup:"#9333ea" }},
  region_t2: {{ KR:"#2563eb", CN:"#dc2626", EMEA:"#16a34a", NA:"#f59e0b", APAC:"#0891b2", VN:"#db2777", BR:"#65a30d", LATAM:"#9333ea" }},
  region_t1: {{ KR:"#2563eb", CN:"#dc2626", EMEA:"#16a34a", NA:"#f59e0b", APAC:"#0891b2", VN:"#db2777", BR:"#65a30d", LATAM:"#9333ea" }}
}};
const FALLBACK_COLORS = ["#2563eb","#ea580c","#16a34a","#9333ea","#dc2626","#0891b2","#ca8a04","#db2777","#4f46e5","#64748b"];
const el = id => document.getElementById(id);

function fmt(v, d=3, signed=false) {{
  if (v === null || v === undefined || !Number.isFinite(v)) return "N/A";
  return (signed && v > 0 ? "+" : "") + Number(v).toFixed(d);
}}

function olsStats(xs, ys) {{
  const n = xs.length;
  if (n < 3) return null;
  let sx=0, sy=0, sxx=0, syy=0, sxy=0;
  for (let i=0; i<n; i++) {{
    sx += xs[i]; sy += ys[i]; sxx += xs[i]*xs[i]; syy += ys[i]*ys[i]; sxy += xs[i]*ys[i];
  }}
  const mx = sx/n, my = sy/n;
  const vx = sxx - n*mx*mx, vy = syy - n*my*my, cov = sxy - n*mx*my;
  if (vx <= 1e-12 || vy <= 1e-12) return null;
  const slope = cov / vx;
  const intercept = my - slope * mx;
  const r = cov / Math.sqrt(vx * vy);
  return {{ slope, intercept, r, r2: r*r }};
}}

function populate() {{
  const sm = el("sel-metric");
  CFG.metrics.forEach(([k, lbl]) => {{
    const o = document.createElement("option"); o.value = k; o.textContent = lbl; sm.appendChild(o);
  }});
  [["sel-t2-reg", CFG.t2Regions], ["sel-t1-reg", CFG.t1Regions]].forEach(([id, regs]) => {{
    const s = el(id);
    s.innerHTML =
      `<option value="all">All Regions</option>` +
      `<option value="major4">Major 4 (KR/CN/EMEA/NA)</option>` +
      `<option value="top6">Top 6 (+ APAC/LCP + BR/CBLOL)</option>` +
      `<option value="western">Western (NA / EMEA)</option>`;
    regs.forEach(r => {{ const o = document.createElement("option"); o.value = r; o.textContent = r; s.appendChild(o); }});
  }});
  ["sel-t2-yr-min","sel-t2-yr-max","sel-t1-yr-min","sel-t1-yr-max"].forEach(id => {{
    const s = el(id);
    CFG.years.forEach(y => {{ const o = document.createElement("option"); o.value = String(y); o.textContent = String(y); s.appendChild(o); }});
  }});
}}

function resetInit() {{
  el("sel-metric").value = CFG.init.metric;
  el("sel-t2-reg").value = "all";
  el("sel-t1-reg").value = "all";
  el("sel-t2-yr-min").value = "2014";
  el("sel-t2-yr-max").value = "2026";
  el("sel-t1-yr-min").value = "2014";
  el("sel-t1-yr-max").value = "2026";
  el("sel-pos").value = CFG.init.position;
  el("sel-traj").value = "all";
  el("sel-color").value = "cross_tier_trajectory";
  el("sel-labels").value = "auto";
  el("inp-min-t2").value = String(CFG.init.minGamesT2);
  el("inp-min-t1").value = String(CFG.init.minGamesT1);
  el("inp-hl").value = CFG.init.highlight;
}}

function updatePlot() {{
  const metric = el("sel-metric").value;
  const metricLabel = (CFG.metrics.find(m => m[0] === metric) || [metric, metric])[1];
  const xCol = `${{metric}}_t2`, yCol = `${{metric}}_t1`;
  const t2Reg = el("sel-t2-reg").value, t1Reg = el("sel-t1-reg").value;
  let t2Min = parseInt(el("sel-t2-yr-min").value, 10), t2Max = parseInt(el("sel-t2-yr-max").value, 10);
  if (t2Min > t2Max) {{ [t2Min, t2Max] = [t2Max, t2Min]; }}
  let t1Min = parseInt(el("sel-t1-yr-min").value, 10), t1Max = parseInt(el("sel-t1-yr-max").value, 10);
  if (t1Min > t1Max) {{ [t1Min, t1Max] = [t1Max, t1Min]; }}
  const pos = el("sel-pos").value, traj = el("sel-traj").value, colorBy = el("sel-color").value;
  const labelMode = el("sel-labels").value;
  const minT2 = Math.max(1, parseInt(el("inp-min-t2").value || "1", 10));
  const minT1 = Math.max(1, parseInt(el("inp-min-t1").value || "1", 10));
  const hlTerms = el("inp-hl").value.split(",").map(s => s.trim().toLowerCase()).filter(Boolean);

  const matchesRegion = (regFilter, regionVal) => {{
    if (regFilter === "all") return true;
    if (regFilter === "major4") return CFG.majorRegions.includes(regionVal);
    if (regFilter === "top6") return CFG.top6Regions.includes(regionVal);
    if (regFilter === "western") return CFG.westernRegions.includes(regionVal);
    return regionVal === regFilter;
  }};

  const filtered = [];
  for (const r of DATA) {{
    if (r.games_t2 < minT2 || r.games_t1 < minT1) continue;
    if (r[xCol] === null || r[yCol] === null) continue;
    if (!matchesRegion(t2Reg, r.region_t2)) continue;
    if (!matchesRegion(t1Reg, r.region_t1)) continue;
    if (r.last_year_t2 < t2Min || r.first_year_t2 > t2Max) continue;
    if (r.last_year_t1 < t1Min || r.first_year_t1 > t1Max) continue;
    if (pos !== "all" && r.position !== pos) continue;
    if (traj !== "all" && r.cross_tier_trajectory !== traj) continue;
    filtered.push(r);
  }}

  const hover = r => (
    `<b>${{r.playername}}</b> (${{String(r.position).toUpperCase()}} | ${{r.cross_tier_trajectory}})<br>` +
    `Tier 2: ${{r.games_t2}}g (${{r.first_year_t2}}–${{r.last_year_t2}}, ${{r.primary_league_t2}} / ${{r.region_t2}})<br>` +
    `Tier 1: ${{r.games_t1}}g (${{r.first_year_t1}}–${{r.last_year_t1}}, ${{r.primary_league_t1}} / ${{r.region_t1}})<br>` +
    `<b>${{metricLabel}}:</b> T2 ${{fmt(r[xCol], 3, true)}} → T1 ${{fmt(r[yCol], 3, true)}}`
  );

  const groups = new Map();
  for (const r of filtered) {{
    const g = String(r[colorBy] || "Other");
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(r);
  }}
  const pal = PALETTES[colorBy] || {{}};
  const keys = Object.keys(pal).filter(k => groups.has(k));
  Array.from(groups.keys()).sort().forEach(k => {{ if (!keys.includes(k)) keys.push(k); }});

  const matchesHl = (pk, term) => {{
    if (!term.includes("*")) return pk === term;
    const parts = term.split("*");
    if (!pk.startsWith(parts[0]) || !pk.endsWith(parts[parts.length - 1])) return false;
    let pos = 0;
    for (const part of parts) {{
      const idx = pk.indexOf(part, pos);
      if (idx === -1) return false;
      pos = idx + part.length;
    }}
    return true;
  }};

  const hlSet = new Set();
  const hl = [];
  if (hlTerms.length) {{
    for (const r of filtered) {{
      if (hlTerms.some(t => matchesHl(r.player_key, t))) {{
        hlSet.add(r);
        hl.push(r);
      }}
    }}
  }}

  const hasHl = hl.length > 0;
  const showBgLabels = labelMode === "all" || (!hasHl && labelMode === "auto" && filtered.length <= 60);
  const useSvg = showBgLabels || filtered.length <= 150;
  const yrSpan = (a, b) => a === b ? `'${{String(a).slice(-2)}}` : `'${{String(a).slice(-2)}}–'${{String(b).slice(-2)}}`;
  const bridgeLabel = r => `${{r.playername}} (T2 ${{yrSpan(r.first_year_t2, r.last_year_t2)}} / T1 ${{yrSpan(r.first_year_t1, r.last_year_t1)}})`;

  const colorMap = new Map();
  keys.forEach((g, idx) => {{
    colorMap.set(g, pal[g] || FALLBACK_COLORS[idx % FALLBACK_COLORS.length]);
  }});

  const traces = keys.map(g => {{
    const allRows = groups.get(g);
    const rows = hasHl ? allRows.filter(r => !hlSet.has(r)) : allRows;
    const trace = {{
      type: useSvg ? "scatter" : "scattergl",
      mode: showBgLabels ? "markers+text" : "markers",
      name: `${{g}} (n=${{allRows.length}})`,
      x: rows.map(r => r[xCol]), y: rows.map(r => r[yCol]),
      hovertext: rows.map(hover), hoverinfo: "text",
      marker: {{
        color: colorMap.get(g),
        size: rows.map(r => Math.min(22, Math.max(6, Math.sqrt(Math.min(r.games_t2, r.games_t1)) * 1.9))),
        opacity: hasHl ? 0.14 : 0.75,
        line: {{ width: hasHl ? 0.4 : 0.6, color: hasHl ? "rgba(15,23,42,0.12)" : "#0f172a" }}
      }}
    }};
    if (showBgLabels) {{
      trace.text = rows.map(bridgeLabel);
      trace.textposition = "top center";
      trace.textfont = {{ size: 10, color: hasHl ? "rgba(30,41,59,0.28)" : "#1e293b" }};
    }}
    return trace;
  }});

  const xs = filtered.map(r => r[xCol]), ys = filtered.map(r => r[yCol]);
  const fit = olsStats(xs, ys);
  if (fit) {{
    const sortedX = [...xs].sort((a,b) => a - b);
    const xLo = sortedX[Math.floor(sortedX.length * 0.01)];
    const xHi = sortedX[Math.floor(sortedX.length * 0.99)];
    traces.push({{
      type: "scatter", mode: "lines",
      name: `OLS Fit (r=${{fit.r.toFixed(3)}}, R²=${{fit.r2.toFixed(3)}}, slope=${{fit.slope.toFixed(2)}})`,
      x: [xLo, xHi], y: [fit.slope*xLo + fit.intercept, fit.slope*xHi + fit.intercept],
      line: {{ color: hasHl ? "rgba(15,23,42,0.35)" : "#0f172a", width: 2.0 }}
    }});
  }}

  if (hasHl) {{
    traces.push({{
      type: "scatter", mode: "markers+text", name: `Highlighted (${{hl.length}})`,
      x: hl.map(r => r[xCol]), y: hl.map(r => r[yCol]),
      text: hl.map(r => `<b>${{bridgeLabel(r)}}</b>`), textposition: "top center",
      textfont: {{ size: 11.5, color: "#0f172a" }},
      hovertext: hl.map(hover), hoverinfo: "text",
      marker: {{
        color: hl.map(r => colorMap.get(String(r[colorBy] || "Other")) || "#facc15"),
        size: hl.map(r => Math.max(13, Math.min(24, Math.sqrt(Math.min(r.games_t2, r.games_t1)) * 2.1))),
        symbol: "star",
        opacity: 1.0,
        line: {{ width: 1.8, color: "#0f172a" }}
      }}
    }});
  }}

  const ref = (metric.endsWith("_adj") || metric.endsWith("_adj_z")) ? 0 : (xs.length ? xs.reduce((a,b)=>a+b,0)/xs.length : 0);
  const annotStyle = {{ xref:"paper", yref:"paper", showarrow:false, font:{{size:11,color:"rgba(71,85,105,0.9)"}}, bgcolor:"rgba(255,255,255,0.72)", borderpad:3 }};

  Plotly.react("chart", traces, {{
    template: "plotly_white",
    margin: {{ l: 68, r: 28, t: 44, b: 56 }},
    xaxis: {{ title: `Tier 2 — ${{metricLabel}}`, zeroline: false }},
    yaxis: {{ title: `Tier 1 — ${{metricLabel}}`, zeroline: false }},
    hovermode: "closest",
    legend: {{ orientation: "h", yanchor: "bottom", y: 1.01, xanchor: "right", x: 1.0 }},
    shapes: [
      {{ type:"line", x0:ref, x1:ref, y0:0, y1:1, xref:"x", yref:"paper", line:{{color:"#475569",width:1.5,dash:"dash"}} }},
      {{ type:"line", x0:0, x1:1, y0:ref, y1:ref, xref:"paper", yref:"y", line:{{color:"#475569",width:1.5,dash:"dash"}} }}
    ],
    annotations: [
      {{ ...annotStyle, x:0.99, y:0.99, xanchor:"right", yanchor:"top", text:"Q1: Strong T2 + Strong T1 (Translated)" }},
      {{ ...annotStyle, x:0.01, y:0.99, xanchor:"left", yanchor:"top", text:"Q2: Modest T2 + Strong T1 (Outperformed)" }},
      {{ ...annotStyle, x:0.01, y:0.01, xanchor:"left", yanchor:"bottom", text:"Q3: Below Avg T2 + Below Avg T1" }},
      {{ ...annotStyle, x:0.99, y:0.01, xanchor:"right", yanchor:"bottom", text:"Q4: Strong T2 + Struggled T1 (Drop-off)" }}
    ]
  }}, {{ responsive: true, displaylogo: false }});

  const corrStr = fit ? ` | Pearson r=${{fit.r.toFixed(3)}} (R²=${{fit.r2.toFixed(3)}})` : "";
  window.__exportRows = hasHl ? hl : filtered;
  window.__exportLabel = hasHl ? "highlighted" : "filtered";
  el("btn-export").textContent = hasHl ? `Export CSV (${{hl.length}})` : `Export CSV (${{filtered.length}})`;
  el("summary-pill").textContent = `Showing ${{filtered.length.toLocaleString()}} cross-tier pairs | T2 ${{t2Min}}–${{t2Max}} → T1 ${{t1Min}}–${{t1Max}}${{corrStr}}`;
}}

function getExportCols() {{
  const metaCols = _TBL.cols.filter(c => !(c in CFG.metricLabels));
  const baseOf = c => c.replace(/_adj_z$/, "").replace(/_adj$/, "");
  const xBase = baseOf(el("sel-x").value);
  const yBase = baseOf(el("sel-y").value);
  const metricCols = [];
  for (const b of [xBase, yBase]) {{
    for (const c of [b, `${{b}}_adj`, `${{b}}_adj_z`]) {{
      if (_TBL.cols.includes(c) && !metricCols.includes(c)) metricCols.push(c);
    }}
  }}
  return [...metaCols, ...metricCols];
}}

function downloadCsv(rows, filename) {{
  if (!rows || !rows.length) return;
  const cols = getExportCols();
  const esc = v => {{
    if (v === null || v === undefined) return "";
    const s = String(v);
    return (s.includes(",") || s.includes('"') || s.includes("\\n")) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }};
  const lines = [cols.join(",")];
  for (const r of rows) lines.push(cols.map(c => esc(r[c])).join(","));
  const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}}

populate();
resetInit();
updatePlot();

["sel-metric","sel-t2-reg","sel-t1-reg","sel-t2-yr-min","sel-t2-yr-max","sel-t1-yr-min","sel-t1-yr-max","sel-pos","sel-traj","sel-color","sel-labels","inp-min-t2","inp-min-t1"]
  .forEach(id => el(id).addEventListener("change", updatePlot));
let tmr = null;
el("inp-hl").addEventListener("input", () => {{ clearTimeout(tmr); tmr = setTimeout(updatePlot, 180); }});
el("btn-reset").addEventListener("click", () => {{ resetInit(); updatePlot(); }});
el("btn-export").addEventListener("click", () => {{
  downloadCsv(window.__exportRows, `lol_bridge_${{window.__exportLabel}}.csv`);
}});
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate interactive Plotly 4-quadrant HTML explorer with live filters.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--mode", choices=["career", "season", "bridge"], default="career")
    parser.add_argument("--position", choices=["all", "top", "jng", "mid", "bot", "sup"], default="all")
    parser.add_argument("--tier", choices=["all", "t1_t2", "Tier 1", "Tier 2", "International"], default="all")
    parser.add_argument("--region", type=str, default="all", help="Initial region filter (e.g. all, major4, KR, CN, EMEA, NA).")
    parser.add_argument("--year-min", type=int, default=2014, help="Initial minimum year (default retains all 2014-2026).")
    parser.add_argument("--year-max", type=int, default=2026)
    parser.add_argument("--min-games", type=int, default=20, help="Initial min games shown in UI filter.")
    parser.add_argument(
        "--embed-min-games",
        type=int,
        default=10,
        help="Minimum games threshold for rows embedded in the HTML (allows lowering UI filter without re-running).",
    )
    parser.add_argument("--cross-tier-only", action="store_true", help="Default UI to cross-tier players only.")
    parser.add_argument("--color-by", choices=["tier", "trajectory", "region", "position"], default="tier")
    parser.add_argument("--x", dest="x_col", type=str, default=None, help="Optional initial custom X-axis column.")
    parser.add_argument("--y", dest="y_col", type=str, default=None, help="Optional initial custom Y-axis column.")
    parser.add_argument("--bridge-metric", type=str, default="dpm_adj_z", help="Initial metric for --mode bridge.")
    parser.add_argument("--highlight", nargs="*", default=[], help="Initial player names to highlight.")
    parser.add_argument("--out", type=Path, default=None, help="Output HTML file path.")
    args = parser.parse_args()

    plots_dir = args.processed_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    embed_floor = min(args.embed_min_games, args.min_games)

    if args.mode == "bridge":
        df = pd.read_parquet(args.processed_dir / "player_t2_t1_bridge.parquet")
        df = df[(df["games_t2"] >= embed_floor) & (df["games_t1"] >= embed_floor)].copy()
        html = render_bridge_html(
            df,
            init_metric=args.bridge_metric,
            init_position=args.position,
            init_min_games=args.min_games,
            highlight=args.highlight,
        )
        out_path = args.out or (plots_dir / f"quadrant_bridge_{args.bridge_metric}_{args.position}.html")
    else:
        fname = "player_career_by_tier.parquet" if args.mode == "career" else "player_season_stats.parquet"
        df = pd.read_parquet(args.processed_dir / fname)
        df = df[df["games"] >= embed_floor].copy()
        html = render_standard_html(
            df,
            mode=args.mode,
            init_position=args.position,
            init_tier=args.tier,
            init_region=args.region,
            init_year_min=args.year_min,
            init_year_max=args.year_max,
            init_min_games=args.min_games,
            init_color_by=args.color_by,
            init_x=args.x_col,
            init_y=args.y_col,
            init_cross_tier=args.cross_tier_only,
            highlight=args.highlight,
        )
        out_path = args.out or (plots_dir / f"quadrant_{args.mode}_{args.position}.html")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote interactive HTML explorer ({len(df):,} embedded rows, {size_mb:.2f} MB) -> {out_path}")


if __name__ == "__main__":
    main()
