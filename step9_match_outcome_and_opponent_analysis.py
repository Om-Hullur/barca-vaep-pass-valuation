import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from statsbombpy import sb
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ==========================================
# 1. FETCH MATCH SCORES & OPPONENT METADATA (2017-2021)
# ==========================================
print("1. Fetching match scores & opponent metadata across 2017-2021...")
SEASONS = {"2017/18": 1, "2018/19": 4, "2019/20": 42, "2020/21": 90}
match_rows = []

for season_label, season_id in SEASONS.items():
    m_df = sb.matches(competition_id=11, season_id=season_id)
    barca_m = m_df[(m_df["home_team"] == "Barcelona") | (m_df["away_team"] == "Barcelona")].copy()
    for _, r in barca_m.iterrows():
        is_home = r["home_team"] == "Barcelona"
        barca_goals = int(r["home_score"] if is_home else r["away_score"])
        opp_goals = int(r["away_score"] if is_home else r["home_score"])
        opponent = r["away_team"] if is_home else r["home_team"]
        gd = barca_goals - opp_goals

        if gd >= 3:
            outcome_bucket = "1. Big Win (+3 or more)"
        elif gd >= 1:
            outcome_bucket = "2. Narrow Win (+1 or +2)"
        elif gd == 0:
            outcome_bucket = "3. Draw (0)"
        else:
            outcome_bucket = "4. Loss (-1 or worse)"

        match_rows.append({
            "match_id": r["match_id"],
            "season": season_label,
            "venue": "Home" if is_home else "Away",
            "opponent": opponent,
            "barca_goals": barca_goals,
            "opp_goals": opp_goals,
            "goal_diff": gd,
            "points": 3 if gd > 0 else (1 if gd == 0 else 0),
            "outcome_bucket": outcome_bucket,
        })

matches_meta = pd.DataFrame(match_rows)

# Classify Opponent Quality into 3 Empirical Tiers based on historical La Liga strength
ELITE_OPPONENTS = {
    "Real Madrid", "Atlético Madrid", "Sevilla", "Valencia",
    "Villarreal", "Real Sociedad", "Athletic Club", "Real Betis"
}
BOTTOM_OPPONENTS = {
    "Huesca", "Leganés", "Valladolid", "Mallorca", "Alavés",
    "Eibar", "Elche", "Cádiz", "Las Palmas", "Deportivo La Coruna",
    "Málaga", "Rayo Vallecano", "Girona"
}

def classify_opponent_tier(opp):
    if opp in ELITE_OPPONENTS:
        return "1. Top-8 / European Rivals"
    if opp in BOTTOM_OPPONENTS:
        return "3. Lower-Table / Relegation Fight"
    return "2. Mid-Table Opposition"

matches_meta["opponent_tier"] = matches_meta["opponent"].apply(classify_opponent_tier)
print(f"   Loaded {len(matches_meta)} matches | Overall Record: {(matches_meta['goal_diff']>0).sum()}W - {(matches_meta['goal_diff']==0).sum()}D - {(matches_meta['goal_diff']<0).sum()}L")

# ==========================================
# 2. LOAD CACHED EVENTS & COMPUTE PASS-LEVEL VAEP + REGRET
# ==========================================
print("2. Loading cached events and scoring match-by-match passing decisions...")
events = pd.read_pickle("barca_events_2017_2021.pkl")

K_HORIZON = 10
is_shot_goal = (events["type"] == "Shot") & (events.get("shot_outcome") == "Goal")
is_own_goal = events["type"] == "Own Goal For"
events["is_goal_event"] = (is_shot_goal | is_own_goal).astype(int)

y_scores = np.zeros(len(events), dtype=np.int32)
y_concedes = np.zeros(len(events), dtype=np.int32)
for (_, _), grp in events.groupby(["match_id", "period"], sort=False):
    idxs = grp.index.to_numpy()
    teams = grp["team"].astype(str).to_numpy()
    for g_pos in np.where(grp["is_goal_event"].to_numpy() == 1)[0]:
        sc_team = teams[g_pos]
        for p in range(max(0, g_pos - K_HORIZON), g_pos):
            if teams[p] == sc_team:
                y_scores[idxs[p]] = 1
            elif teams[p] != "nan":
                y_concedes[idxs[p]] = 1
events["y_scores"] = y_scores
events["y_concedes"] = y_concedes

def extract_xy(series):
    coords = series.apply(lambda v: v if isinstance(v, list) and len(v) >= 2 else [np.nan, np.nan])
    arr = np.vstack(coords.to_numpy())
    return arr[:, 0], arr[:, 1]

def add_geom(df):
    df["dx"] = df["end_x"] - df["start_x"]
    df["dy"] = df["end_y"] - df["start_y"]
    df["pass_length"] = np.hypot(df["dx"], df["dy"])
    df["pass_angle"] = np.arctan2(df["dy"], df["dx"])
    df["start_dist_goal"] = np.hypot(120.0 - df["start_x"], 40.0 - df["start_y"])
    df["end_dist_goal"] = np.hypot(120.0 - df["end_x"], 40.0 - df["end_y"])
    df["goal_dist_gain"] = df["start_dist_goal"] - df["end_dist_goal"]
    df["start_angle_goal"] = np.abs(np.arctan2(40.0 - df["start_y"], 120.0 - df["start_x"]))
    df["end_angle_goal"] = np.abs(np.arctan2(40.0 - df["end_y"], 120.0 - df["end_x"]))
    df["is_switch"] = (np.abs(df["dy"]) > 30.0).astype(int)
    df["is_into_box"] = ((df["end_x"] >= 102.0) & (df["end_y"].between(18.0, 62.0))).astype(int)
    df["is_progressive"] = (df["goal_dist_gain"] >= 10.0).astype(int)
    return df

events["start_x"], events["start_y"] = extract_xy(events["location"])
events["end_x"], events["end_y"] = extract_xy(events.get("pass_end_location", pd.Series([None] * len(events))))
events["time_sec"] = events["minute"] * 60 + events["second"]
events["dt_prev"] = events.groupby(["match_id", "period"])["time_sec"].diff().fillna(0).clip(0, 30)
events["same_team_prev"] = (events["team"] == events.groupby(["match_id", "period"])["team"].shift(1)).astype(int)

# Compute opponent pressing intensity per match (opponent defensive actions + pressured Barca passes)
opp_pressure_by_match = (
    events[(events["team"] == "Barcelona") & (events["type"] == "Pass")]
    .assign(up=lambda d: d.get("under_pressure", pd.Series(False, index=d.index)).fillna(False).astype(int))
    .groupby("match_id")["up"].mean()
    .rename("pressure_faced_rate")
)

passes = events[
    (events["team"] == "Barcelona") & (events["type"] == "Pass")
    & events["start_x"].notna() & events["end_x"].notna()
].copy()
passes["pass_completed"] = passes["pass_outcome"].isna().astype(int)
passes["under_pressure_flag"] = passes.get("under_pressure", pd.Series(False, index=passes.index)).fillna(False).astype(int)
passes = add_geom(passes)

FEATURE_COLS = [
    "start_x", "start_y", "end_x", "end_y",
    "dx", "dy", "pass_length", "pass_angle",
    "start_dist_goal", "end_dist_goal", "goal_dist_gain",
    "start_angle_goal", "end_angle_goal",
    "under_pressure_flag", "dt_prev", "same_team_prev",
    "is_switch", "is_into_box", "is_progressive",
]

def eval_xvaep(df_in, c_comp, c_sc, c_co):
    df = add_geom(df_in.copy())
    p = c_comp.predict_proba(df[FEATURE_COLS])[:, 1]
    z = df[FEATURE_COLS].copy()
    z["end_x"], z["end_y"] = z["start_x"], z["start_y"]
    z["dx"], z["dy"], z["pass_length"], z["pass_angle"] = 0.0, 0.0, 0.0, 0.0
    z["end_dist_goal"], z["goal_dist_gain"], z["end_angle_goal"] = z["start_dist_goal"], 0.0, z["start_angle_goal"]
    z["is_switch"], z["is_progressive"] = 0, 0
    z["is_into_box"] = ((z["end_x"] >= 102.0) & (z["end_y"].between(18.0, 62.0))).astype(int)

    z_in = z.copy(); z_in["pass_completed"] = 1
    s_in = df[FEATURE_COLS].copy(); s_in["pass_completed"] = 1
    f_in = df[FEATURE_COLS].copy(); f_in["pass_completed"] = 0

    vb = c_sc.predict_proba(z_in)[:, 1] - c_co.predict_proba(z_in)[:, 1]
    dvs = (c_sc.predict_proba(s_in)[:, 1] - c_co.predict_proba(s_in)[:, 1]) - vb
    dvf = (c_sc.predict_proba(f_in)[:, 1] - c_co.predict_proba(f_in)[:, 1]) - vb
    df["p_comp"] = p
    df["xVAEP"] = p * dvs + (1.0 - p) * dvf
    return df

angles = np.linspace(-np.pi, np.pi, 16, endpoint=False)
offsets = [(r * np.cos(a), r * np.sin(a)) for r in (8.0, 16.0, 26.0, 38.0) for a in angles]
k_cand = len(offsets)
dx_tile = np.array([o[0] for o in offsets])
dy_tile = np.array([o[1] for o in offsets])

fold_dfs = []
for s_name in ["2017/18", "2018/19", "2019/20", "2020/21"]:
    tr = passes[passes["season"] != s_name]
    te = passes[passes["season"] == s_name].copy()

    c_comp = CalibratedClassifierCV(
        lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31, colsample_bytree=0.85, subsample=0.85, random_state=42, verbose=-1),
        method="isotonic", cv=3
    ).fit(tr[FEATURE_COLS], tr["pass_completed"])

    v_cols = FEATURE_COLS + ["pass_completed"]
    c_sc = CalibratedClassifierCV(
        lgb.LGBMClassifier(n_estimators=90, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=50, reg_lambda=5.0, random_state=42, verbose=-1),
        method="sigmoid", cv=3
    ).fit(tr[v_cols], tr["y_scores"])
    c_co = CalibratedClassifierCV(
        lgb.LGBMClassifier(n_estimators=60, learning_rate=0.02, max_depth=2, num_leaves=4, min_child_samples=80, reg_lambda=10.0, random_state=42, verbose=-1),
        method="sigmoid", cv=3
    ).fit(tr[v_cols], tr["y_concedes"])

    te = eval_xvaep(te, c_comp, c_sc, c_co)

    chunks = []
    for i in range(0, len(te), 5000):
        sub = te.iloc[i : i + 5000].copy()
        n_sub = len(sub)
        rep = sub.loc[sub.index.repeat(k_cand)].copy().reset_index(drop=True)
        rep["orig_idx"] = np.repeat(sub.index.to_numpy(), k_cand)
        rep["end_x"] = np.clip(rep["start_x"] + np.tile(dx_tile, n_sub), 1.0, 119.0)
        rep["end_y"] = np.clip(rep["start_y"] + np.tile(dy_tile, n_sub), 1.0, 79.0)
        cand = eval_xvaep(rep, c_comp, c_sc, c_co)
        best = cand.loc[cand.groupby("orig_idx")["xVAEP"].idxmax()].set_index("orig_idx")
        sub["opt_xVAEP"] = best["xVAEP"]
        sub["decision_regret"] = np.maximum(0.0, sub["opt_xVAEP"] - sub["xVAEP"])
        sub["near_optimal"] = (sub["xVAEP"] >= 0.85 * sub["opt_xVAEP"]).astype(int)
        chunks.append(sub)
    fold_dfs.append(pd.concat(chunks))

all_passes = pd.concat(fold_dfs, ignore_index=True)

# ==========================================
# 3. AGGREGATE TO MATCH LEVEL & MERGE OUTCOMES
# ==========================================
match_stats = (
    all_passes.groupby("match_id")
    .agg(
        total_passes=("pass_completed", "count"),
        pass_comp_rate=("pass_completed", "mean"),
        avg_pass_length=("pass_length", "mean"),
        progressive_pass_rate=("is_progressive", "mean"),
        box_entry_passes=("is_into_box", "sum"),
        switch_passes=("is_switch", "sum"),
        avg_tempo_sec=("dt_prev", "mean"),
        total_chosen_xVAEP=("xVAEP", "sum"),
        mean_xVAEP_per100=("xVAEP", lambda s: s.mean() * 100),
        mean_regret_per100=("decision_regret", lambda s: s.mean() * 100),
        near_opt_rate=("near_optimal", "mean"),
    )
    .reset_index()
)

match_full = matches_meta.merge(match_stats, on="match_id").merge(opp_pressure_by_match, on="match_id")
match_full.to_csv("results/match_level_outcomes_and_tactics.csv", index=False)

# A. Correlation Analysis with Goal Difference (Winning Margin)
metrics_to_correlate = [
    ("total_chosen_xVAEP", "Total Match Chosen xVAEP"),
    ("mean_xVAEP_per100", "Mean Chosen xVAEP / 100 Passes"),
    ("box_entry_passes", "Penalty Box Entry Passes"),
    ("progressive_pass_rate", "Progressive Pass Rate (%)"),
    ("near_opt_rate", "Near-Optimal Decision Rate (%)"),
    ("total_passes", "Total Pass Volume"),
    ("pass_comp_rate", "Raw Pass Completion %"),
    ("mean_regret_per100", "Mean Decision Regret / 100 Passes"),
    ("pressure_faced_rate", "Opponent Pressing Intensity (%)"),
    ("avg_tempo_sec", "Inter-Event Tempo (sec, lower = faster)"),
]

corr_rows = []
for col, label in metrics_to_correlate:
    r_p, p_p = pearsonr(match_full[col], match_full["goal_diff"])
    r_s, p_s = spearmanr(match_full[col], match_full["goal_diff"])
    corr_rows.append({
        "tactical_metric": label,
        "pearson_r_with_GD": r_p,
        "pearson_p_value": p_p,
        "spearman_rho_with_GD": r_s,
        "significant_95": "Yes" if p_p < 0.05 else "No",
    })

corr_df = pd.DataFrame(corr_rows).sort_values("pearson_r_with_GD", ascending=False)
corr_df.to_csv("results/goal_difference_correlations.csv", index=False)
print("\n=== CORRELATION WITH WINNING MARGIN (GOAL DIFFERENCE ACROSS 138 MATCHES) ===")
print(corr_df.round(4).to_string(index=False))

# B. Breakdown by Match Outcome & Margin of Victory
outcome_summary = (
    match_full.groupby("outcome_bucket")
    .agg(
        matches=("match_id", "count"),
        avg_GD=("goal_diff", "mean"),
        passes_per_game=("total_passes", "mean"),
        comp_rate=("pass_comp_rate", "mean"),
        prog_rate=("progressive_pass_rate", "mean"),
        box_entries=("box_entry_passes", "mean"),
        chosen_xVAEP_per100=("mean_xVAEP_per100", "mean"),
        regret_per100=("mean_regret_per100", "mean"),
        near_opt_rate=("near_opt_rate", "mean"),
    )
)
outcome_summary.to_csv("results/outcome_margin_tactical_breakdown.csv")
print("\n=== HOW BARCELONA PLAYED BY MATCH OUTCOME & MARGIN OF VICTORY ===")
print(outcome_summary.round(4).to_string())

# C. Breakdown by Opponent Quality Tier
tier_summary = (
    match_full.groupby("opponent_tier")
    .agg(
        matches=("match_id", "count"),
        win_rate=("points", lambda s: (s == 3).mean()),
        avg_GD=("goal_diff", "mean"),
        pressure_faced=("pressure_faced_rate", "mean"),
        passes_per_game=("total_passes", "mean"),
        comp_rate=("pass_comp_rate", "mean"),
        prog_rate=("progressive_pass_rate", "mean"),
        box_entries=("box_entry_passes", "mean"),
        chosen_xVAEP_per100=("mean_xVAEP_per100", "mean"),
        regret_per100=("mean_regret_per100", "mean"),
        near_opt_rate=("near_opt_rate", "mean"),
    )
)
tier_summary.to_csv("results/opponent_quality_tactical_comparison.csv")
print("\n=== HOW BARCELONA PLAYED BY OPPONENT QUALITY TIER ===")
print(tier_summary.round(4).to_string())

# ==========================================
# 4. GENERATE FIGURES 5 & 6
# ==========================================
# Fig 5: Correlation with Goal Difference + Chosen xVAEP vs Margin of Victory
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), facecolor="#0e1117")
for ax in axes:
    ax.set_facecolor("#161b22"); ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_color("#30363d")

plot_c = corr_df.iloc[::-1]
bar_cols = ["#00f5d4" if v > 0 else "#f43f5e" for v in plot_c["pearson_r_with_GD"]]
axes[0].barh(plot_c["tactical_metric"], plot_c["pearson_r_with_GD"], color=bar_cols)
axes[0].axvline(0, color="white", lw=0.8)
axes[0].set_title("Correlation (Pearson r) with Match Goal Difference", color="white", fontsize=11.5)
axes[0].set_xlabel("Pearson r (Positive = Higher in Big Wins, Negative = Higher in Losses)", color="white")

# Right: Scatter of Match Total Chosen xVAEP vs Goal Difference colored by Opponent Tier
tier_colors = {
    "1. Top-8 / European Rivals": "#f43f5e",
    "2. Mid-Table Opposition": "#38bdf8",
    "3. Lower-Table / Relegation Fight": "#00f5d4",
}
for tier, grp in match_full.groupby("opponent_tier"):
    axes[1].scatter(grp["total_chosen_xVAEP"], grp["goal_diff"], label=tier, color=tier_colors[tier], s=55, alpha=0.85, edgecolors="white")

m_slope, b_int = np.polyfit(match_full["total_chosen_xVAEP"], match_full["goal_diff"], 1)
x_line = np.linspace(match_full["total_chosen_xVAEP"].min(), match_full["total_chosen_xVAEP"].max(), 100)
axes[1].plot(x_line, m_slope * x_line + b_int, "--", color="white", lw=1.5, label=f"OLS Fit (r = {pearsonr(match_full['total_chosen_xVAEP'], match_full['goal_diff'])[0]:.2f})")
axes[1].axhline(0, color="#64748b", ls=":", lw=1)
axes[1].set_title("Match Chosen xVAEP vs. Goal Difference by Opponent Quality", color="white", fontsize=11.5)
axes[1].set_xlabel("Match Total Chosen xVAEP", color="white")
axes[1].set_ylabel("Goal Difference (Barca Goals - Opp Goals)", color="white")
axes[1].legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white", fontsize=8.5)

plt.tight_layout()
plt.savefig("figures/5_match_outcome_correlations.png", dpi=220, facecolor="#0e1117")
plt.close()

# Fig 6: Tactical Shift by Opponent Quality Tier
fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor="#0e1117")
for ax in axes:
    ax.set_facecolor("#161b22"); ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_color("#30363d")

short_tiers = ["Top-8 Rivals", "Mid-Table", "Lower-Table"]
t_cols = ["#f43f5e", "#38bdf8", "#00f5d4"]

axes[0].bar(short_tiers, tier_summary["pressure_faced"] * 100, color=t_cols)
axes[0].set_title("Opponent Pressing Intensity (%)", color="white", fontsize=11)
axes[0].set_ylabel("% of Barca Passes Under Pressure", color="white")

axes[1].bar(short_tiers, tier_summary["chosen_xVAEP_per100"], color=t_cols)
axes[1].set_title("Chosen Threat Created (xVAEP / 100)", color="white", fontsize=11)
axes[1].set_ylabel("Mean Chosen xVAEP per 100 Passes", color="white")

axes[2].bar(short_tiers, tier_summary["regret_per100"], color=t_cols)
axes[2].set_title("Decision Regret / 100 Passes", color="white", fontsize=11)
axes[2].set_ylabel("Missed Expected Value per 100 Passes", color="white")

plt.tight_layout()
plt.savefig("figures/6_opponent_quality_tactical_shift.png", dpi=220, facecolor="#0e1117")
plt.close()

print("\nSaved figures/5_match_outcome_correlations.png, figures/6_opponent_quality_tactical_shift.png, and 3 match-outcome CSVs in results/.")