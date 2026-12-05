import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, roc_curve
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ==========================================
# 1. LOAD CACHED MULTI-SEASON EVENTS (2017-2021)
# ==========================================
print("1. Loading cached FC Barcelona events (2017-2021)...")
events = pd.read_pickle("barca_events_2017_2021.pkl")

# Label K=10 goal windows
K_HORIZON = 10
is_shot_goal = (events["type"] == "Shot") & (events.get("shot_outcome") == "Goal")
is_own_goal = events["type"] == "Own Goal For"
events["is_goal_event"] = (is_shot_goal | is_own_goal).astype(int)

y_scores = np.zeros(len(events), dtype=np.int32)
y_concedes = np.zeros(len(events), dtype=np.int32)

for (_, _), grp in events.groupby(["match_id", "period"], sort=False):
    idxs = grp.index.to_numpy()
    teams = grp["team"].astype(str).to_numpy()
    goal_indices = np.where(grp["is_goal_event"].to_numpy() == 1)[0]
    for g_pos in goal_indices:
        scoring_team = teams[g_pos]
        for p in range(max(0, g_pos - K_HORIZON), g_pos):
            if teams[p] == scoring_team:
                y_scores[idxs[p]] = 1
            elif teams[p] != "nan":
                y_concedes[idxs[p]] = 1

events["y_scores"] = y_scores
events["y_concedes"] = y_concedes

# ==========================================
# 2. TACTICAL & SPATIAL FEATURE ENGINEERING
# ==========================================
def extract_xy(series):
    coords = series.apply(lambda v: v if isinstance(v, list) and len(v) >= 2 else [np.nan, np.nan])
    arr = np.vstack(coords.to_numpy())
    return arr[:, 0], arr[:, 1]

def add_geometric_features(df):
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
events["prev_x"] = events.groupby(["match_id", "period"])["start_x"].shift(1).fillna(events["start_x"])
events["buildup_dx"] = events["start_x"] - events["prev_x"]
events["chain_speed"] = events["buildup_dx"] / (events["dt_prev"] + 1.0)

passes = events[
    (events["team"] == "Barcelona") & (events["type"] == "Pass")
    & events["start_x"].notna() & events["end_x"].notna()
].copy()

passes["pass_completed"] = passes["pass_outcome"].isna().astype(int)
passes["under_pressure_flag"] = passes.get("under_pressure", pd.Series(False, index=passes.index)).fillna(False).astype(int)
passes = add_geometric_features(passes)

passes["sx_bin"] = np.clip((passes["start_x"] // 10).astype(int), 0, 11)
passes["sy_bin"] = np.clip((passes["start_y"] // 10).astype(int), 0, 7)
passes["ex_bin"] = np.clip((passes["end_x"] // 10).astype(int), 0, 11)
passes["ey_bin"] = np.clip((passes["end_y"] // 10).astype(int), 0, 7)

FEATURE_COLS = [
    "start_x", "start_y", "end_x", "end_y",
    "dx", "dy", "pass_length", "pass_angle",
    "start_dist_goal", "end_dist_goal", "goal_dist_gain",
    "start_angle_goal", "end_angle_goal",
    "under_pressure_flag", "dt_prev", "same_team_prev",
    "buildup_dx", "chain_speed", "zone_prior_comp",
    "is_switch", "is_into_box", "is_progressive",
]

# ==========================================
# 3. FEATURE ABLATION & MODEL BENCHMARK (OUT-OF-SEASON 2020/21)
# ==========================================
print("\n2. Running feature ablation & model family benchmark...")
tr_21 = passes[passes["season"] != "2020/21"].copy()
te_21 = passes[passes["season"] == "2020/21"].copy()

gm = float(tr_21["pass_completed"].mean())
pr = tr_21.groupby(["sx_bin", "sy_bin", "ex_bin", "ey_bin"])["pass_completed"].agg(["mean", "count"]).reset_index()
pr["zone_prior_comp"] = (pr["mean"] * pr["count"] + 10 * gm) / (pr["count"] + 10)
pr_lk = pr[["sx_bin", "sy_bin", "ex_bin", "ey_bin", "zone_prior_comp"]]

tr_21 = tr_21.merge(pr_lk, on=["sx_bin", "sy_bin", "ex_bin", "ey_bin"], how="left")
tr_21["zone_prior_comp"] = tr_21["zone_prior_comp"].fillna(gm)
te_21 = te_21.merge(pr_lk, on=["sx_bin", "sy_bin", "ex_bin", "ey_bin"], how="left")
te_21["zone_prior_comp"] = te_21["zone_prior_comp"].fillna(gm)

GEOM_ONLY = ["start_x", "start_y", "end_x", "end_y", "dx", "dy", "pass_length", "pass_angle", "start_dist_goal", "end_dist_goal", "goal_dist_gain"]
GEOM_PRESSURE = GEOM_ONLY + ["start_angle_goal", "end_angle_goal", "under_pressure_flag", "dt_prev", "same_team_prev"]

ablation_rows = []
for label, cols in [
    ("1. Geometry Only", GEOM_ONLY),
    ("2. + Pressure & Tempo", GEOM_PRESSURE),
    ("3. + Chain Speed & Zone Priors", FEATURE_COLS),
]:
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31, colsample_bytree=0.85, subsample=0.85, random_state=42, verbose=-1)
    m.fit(tr_21[cols], tr_21["pass_completed"])
    p = m.predict_proba(te_21[cols])[:, 1]
    ablation_rows.append({
        "feature_set": label,
        "num_features": len(cols),
        "roc_auc": roc_auc_score(te_21["pass_completed"], p),
        "log_loss": log_loss(te_21["pass_completed"], p),
        "brier": brier_score_loss(te_21["pass_completed"], p),
    })

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv("results/ablation_benchmark.csv", index=False)
print(ablation_df.round(4).to_string(index=False))

# LogReg & PyTorch ResMLP for ROC/Calibration comparison plot
X_tr = tr_21[FEATURE_COLS].to_numpy(dtype=np.float32)
y_tr = tr_21["pass_completed"].to_numpy()
X_te = te_21[FEATURE_COLS].to_numpy(dtype=np.float32)
y_te = te_21["pass_completed"].to_numpy()

pred_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

torch.manual_seed(42)
scaler = StandardScaler()
X_tr_s, X_te_s = scaler.fit_transform(X_tr), scaler.transform(X_te)

class ResMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.in_proj = nn.Linear(d, 64)
        self.block = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 64), nn.BatchNorm1d(64))
        self.act = nn.SiLU()
        self.head = nn.Linear(64, 1)
    def forward(self, x):
        h = self.act(self.in_proj(x))
        return self.head(self.act(h + self.block(h))).squeeze(-1)

net = ResMLP(X_tr_s.shape[1])
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
crit = nn.BCEWithLogitsLoss()
loader = DataLoader(TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr, dtype=torch.float32)), batch_size=512, shuffle=True)
net.train()
for _ in range(12):
    for bx, by in loader:
        opt.zero_grad(); crit(net(bx), by).backward(); opt.step()
net.eval()
with torch.no_grad():
    pred_pt = torch.sigmoid(net(torch.tensor(X_te_s))).numpy()

# ==========================================
# 4. ALL-SEASONS (2017-2021) COUNTERFACTUAL OPTIMAL ALTERNATIVE ENGINE
# ==========================================
print("\n3. Evaluating counterfactual optimal pass alternatives across ALL 4 SEASONS (99,138 passes)...")

def classify_better_option(row):
    opt_dx = row["opt_end_x"] - row["start_x"]
    opt_dy = np.abs(row["opt_end_y"] - row["start_y"])
    act_dx = row["end_x"] - row["start_x"]
    if row["opt_end_x"] >= 102.0 and 18.0 <= row["opt_end_y"] <= 62.0 and row["is_into_box"] == 0:
        return "Missed Box Entry"
    if opt_dy > 30.0 and row["is_switch"] == 0:
        return "Missed Weak-Side Switch"
    if opt_dx - act_dx >= 12.0:
        return "Missed Vertical Line-Break"
    return "Suboptimal Angle / Zone"

def score_df(df_in, cal_comp, cal_scores, cal_concedes, prior_lookup, global_prior):
    df = add_geometric_features(df_in.copy())
    if "zone_prior_comp" not in df.columns:
        df["sx_bin"] = np.clip((df["start_x"] // 10).astype(int), 0, 11)
        df["sy_bin"] = np.clip((df["start_y"] // 10).astype(int), 0, 7)
        df["ex_bin"] = np.clip((df["end_x"] // 10).astype(int), 0, 11)
        df["ey_bin"] = np.clip((df["end_y"] // 10).astype(int), 0, 7)
        df = df.merge(prior_lookup, on=["sx_bin", "sy_bin", "ex_bin", "ey_bin"], how="left")
        df["zone_prior_comp"] = df["zone_prior_comp"].fillna(global_prior)

    p_comp = cal_comp.predict_proba(df[FEATURE_COLS])[:, 1]

    zero = df[FEATURE_COLS].copy()
    zero["end_x"], zero["end_y"] = zero["start_x"], zero["start_y"]
    zero["dx"], zero["dy"], zero["pass_length"], zero["pass_angle"] = 0.0, 0.0, 0.0, 0.0
    zero["end_dist_goal"] = zero["start_dist_goal"]
    zero["goal_dist_gain"] = 0.0
    zero["end_angle_goal"] = zero["start_angle_goal"]
    zero["is_switch"], zero["is_progressive"] = 0, 0
    zero["is_into_box"] = ((zero["end_x"] >= 102.0) & (zero["end_y"].between(18.0, 62.0))).astype(int)

    z_in = zero.copy(); z_in["pass_completed"] = 1
    s_in = df[FEATURE_COLS].copy(); s_in["pass_completed"] = 1
    f_in = df[FEATURE_COLS].copy(); f_in["pass_completed"] = 0

    v_base = cal_scores.predict_proba(z_in)[:, 1] - cal_concedes.predict_proba(z_in)[:, 1]
    dv_succ = (cal_scores.predict_proba(s_in)[:, 1] - cal_concedes.predict_proba(s_in)[:, 1]) - v_base
    dv_fail = (cal_scores.predict_proba(f_in)[:, 1] - cal_concedes.predict_proba(f_in)[:, 1]) - v_base

    df["p_comp"] = p_comp
    df["xVAEP"] = p_comp * dv_succ + (1.0 - p_comp) * dv_fail
    return df

angles = np.linspace(-np.pi, np.pi, 16, endpoint=False)
radii = (8.0, 16.0, 26.0, 38.0)
offsets = [(r * np.cos(a), r * np.sin(a)) for r in radii for a in angles]
k_cand = len(offsets)
dx_tile = np.array([o[0] for o in offsets])
dy_tile = np.array([o[1] for o in offsets])

season_results = []
saved_2021_models = None

for target_season in ["2017/18", "2018/19", "2019/20", "2020/21"]:
    tr_f = passes[passes["season"] != target_season].copy()
    te_f = passes[passes["season"] == target_season].copy()

    g_mean = float(tr_f["pass_completed"].mean())
    priors = tr_f.groupby(["sx_bin", "sy_bin", "ex_bin", "ey_bin"])["pass_completed"].agg(["mean", "count"]).reset_index()
    priors["zone_prior_comp"] = (priors["mean"] * priors["count"] + 10 * g_mean) / (priors["count"] + 10)
    p_lk = priors[["sx_bin", "sy_bin", "ex_bin", "ey_bin", "zone_prior_comp"]]

    tr_f = tr_f.merge(p_lk, on=["sx_bin", "sy_bin", "ex_bin", "ey_bin"], how="left")
    tr_f["zone_prior_comp"] = tr_f["zone_prior_comp"].fillna(g_mean)
    te_f = te_f.merge(p_lk, on=["sx_bin", "sy_bin", "ex_bin", "ey_bin"], how="left")
    te_f["zone_prior_comp"] = te_f["zone_prior_comp"].fillna(g_mean)

    cal_comp = CalibratedClassifierCV(
        lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31, colsample_bytree=0.85, subsample=0.85, random_state=42, verbose=-1),
        method="isotonic", cv=3
    ).fit(tr_f[FEATURE_COLS], tr_f["pass_completed"])

    vaep_cols = FEATURE_COLS + ["pass_completed"]
    cal_scores = CalibratedClassifierCV(
        lgb.LGBMClassifier(n_estimators=90, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=50, reg_lambda=5.0, random_state=42, verbose=-1),
        method="sigmoid", cv=3
    ).fit(tr_f[vaep_cols], tr_f["y_scores"])

    cal_concedes = CalibratedClassifierCV(
        lgb.LGBMClassifier(n_estimators=60, learning_rate=0.02, max_depth=2, num_leaves=4, min_child_samples=80, reg_lambda=10.0, random_state=42, verbose=-1),
        method="sigmoid", cv=3
    ).fit(tr_f[vaep_cols], tr_f["y_concedes"])

    scored_te = score_df(te_f, cal_comp, cal_scores, cal_concedes, p_lk, g_mean)

    # Evaluate 64 counterfactual candidates in chunks of 5,000 passes
    chunk_list = []
    for s_idx in range(0, len(scored_te), 5000):
        sub = scored_te.iloc[s_idx : s_idx + 5000].copy()
        n_sub = len(sub)
        rep = sub.loc[sub.index.repeat(k_cand)].copy().reset_index(drop=True)
        rep["orig_idx"] = np.repeat(sub.index.to_numpy(), k_cand)
        rep["end_x"] = np.clip(rep["start_x"] + np.tile(dx_tile, n_sub), 1.0, 119.0)
        rep["end_y"] = np.clip(rep["start_y"] + np.tile(dy_tile, n_sub), 1.0, 79.0)
        rep = rep.drop(columns=["zone_prior_comp"], errors="ignore")

        cand_scored = score_df(rep, cal_comp, cal_scores, cal_concedes, p_lk, g_mean)
        best_rows = cand_scored.loc[cand_scored.groupby("orig_idx")["xVAEP"].idxmax()].set_index("orig_idx")

        sub["opt_end_x"] = best_rows["end_x"]
        sub["opt_end_y"] = best_rows["end_y"]
        sub["opt_p_comp"] = best_rows["p_comp"]
        sub["opt_xVAEP"] = best_rows["xVAEP"]
        sub["decision_regret"] = np.maximum(0.0, sub["opt_xVAEP"] - sub["xVAEP"])
        sub["near_optimal"] = (sub["xVAEP"] >= 0.85 * sub["opt_xVAEP"]).astype(int)
        sub["missed_tactical_type"] = sub.apply(classify_better_option, axis=1)
        chunk_list.append(sub)

    fold_done = pd.concat(chunk_list, ignore_index=False)
    season_results.append(fold_done)

    if target_season == "2020/21":
        saved_2021_models = (cal_comp, cal_scores, cal_concedes, p_lk, g_mean)

    print(
        f"   {target_season} ({len(fold_done):,} passes) | "
        f"Chosen xVAEP/100: {fold_done['xVAEP'].mean()*100:+.4f} | "
        f"Optimal xVAEP/100: {fold_done['opt_xVAEP'].mean()*100:+.4f} | "
        f"Regret/100: {fold_done['decision_regret'].mean()*100:.4f} | "
        f"Near-Opt: {fold_done['near_optimal'].mean()*100:.1f}%"
    )

all_compared = pd.concat(season_results, ignore_index=True)

# Save Season-by-Season Table
season_summary = (
    all_compared.groupby("season")
    .agg(
        passes=("pass_completed", "count"),
        comp_rate=("pass_completed", "mean"),
        chosen_xVAEP_per100=("xVAEP", lambda s: s.mean() * 100),
        optimal_xVAEP_per100=("opt_xVAEP", lambda s: s.mean() * 100),
        mean_regret_per100=("decision_regret", lambda s: s.mean() * 100),
        near_opt_rate=("near_optimal", "mean"),
        top_missed_option=("missed_tactical_type", lambda s: s.mode()[0]),
    )
)
season_summary.to_csv("results/season_by_season_decision_comparison.csv")
print("\n=== SEASON-BY-SEASON COUNTERFACTUAL DECISION COMPARISON (2017-2021) ===")
print(season_summary.round(4).to_string())

# Save All-Seasons Player Decision Leaderboard (min 1,000 passes)
leaderboard = (
    all_compared.groupby("player")
    .agg(
        passes=("pass_completed", "count"),
        comp_rate=("pass_completed", "mean"),
        xVAEP_per100=("xVAEP", lambda s: s.mean() * 100),
        opt_xVAEP_per100=("opt_xVAEP", lambda s: s.mean() * 100),
        mean_regret_per100=("decision_regret", lambda s: s.mean() * 100),
        near_opt_rate=("near_optimal", "mean"),
        total_xVAEP=("xVAEP", "sum"),
        total_missed_xVAEP=("decision_regret", "sum"),
    )
    .query("passes >= 1000")
    .sort_values("mean_regret_per100", ascending=True)
)
leaderboard.to_csv("results/multiseason_decision_comparison_leaderboard.csv")
print("\n=== ALL-SEASONS (2017-2021) PLAYER DECISION REGRET LEADERBOARD (MIN 1,000 PASSES) ===")
print(leaderboard.round(4).to_string())

# ==========================================
# 5. GENERATE ALL 4 RESEARCH FIGURES
# ==========================================
test_2021 = all_compared[all_compared["season"] == "2020/21"]

# Fig 1: ROC & Reliability Calibration
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="#0e1117")
for ax in axes:
    ax.set_facecolor("#161b22"); ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_color("#30363d")

for (name, preds), col in zip(
    [("Logistic Regression", pred_lr), ("PyTorch ResMLP", pred_pt), ("Calibrated LightGBM", test_2021["p_comp"].to_numpy())],
    ["#94a3b8", "#38bdf8", "#00f5d4"],
):
    fpr, tpr, _ = roc_curve(y_te, preds)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_te, preds):.4f})", color=col, lw=2.2)
    pt_y, pt_x = calibration_curve(y_te, preds, n_bins=12, strategy="quantile")
    axes[1].plot(pt_x, pt_y, marker="o", label=name, color=col, lw=2.2)

axes[0].plot([0, 1], [0, 1], "--", color="#64748b", lw=1)
axes[0].set_title("Out-of-Season ROC Curve (2020/21)", color="white", fontsize=12)
axes[0].set_xlabel("False Positive Rate", color="white"); axes[0].set_ylabel("True Positive Rate", color="white")
axes[0].legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white", fontsize=9)

axes[1].plot([0, 1], [0, 1], "--", color="#64748b", lw=1, label="Perfect Calibration")
axes[1].set_title("Probability Calibration (Reliability Curve)", color="white", fontsize=12)
axes[1].set_xlabel("Mean Predicted Probability", color="white"); axes[1].set_ylabel("Observed Completion Frequency", color="white")
axes[1].legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white", fontsize=9)
plt.tight_layout()
plt.savefig("figures/1_calibration_and_roc_benchmark.png", dpi=220, facecolor="#0e1117")
plt.close()

# Fig 2: Ablation & Better Alternatives Breakdown (All 4 Seasons)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), facecolor="#0e1117")
for ax in axes:
    ax.set_facecolor("#161b22"); ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_color("#30363d")

bars = axes[0].barh(ablation_df["feature_set"], ablation_df["roc_auc"], color=["#64748b", "#38bdf8", "#00f5d4"])
axes[0].set_xlim(0.82, 0.93)
axes[0].set_title("Feature Ablation Study (Out-of-Season ROC-AUC)", color="white", fontsize=12)
axes[0].set_xlabel("ROC-AUC on 2020/21 Test Set", color="white")
for bar, val in zip(bars, ablation_df["roc_auc"]):
    axes[0].text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", color="white", fontsize=9.5)

high_regret = all_compared[all_compared["decision_regret"] > all_compared["decision_regret"].quantile(0.75)]
counts = high_regret["missed_tactical_type"].value_counts()
axes[1].barh(counts.index[::-1], counts.values[::-1], color="#f43f5e")
axes[1].set_title("What the Better Decision Was (2017-2021 High-Regret Passes)", color="white", fontsize=12)
axes[1].set_xlabel("Count Across 4 Seasons (Top-Quartile Regret)", color="white")
plt.tight_layout()
plt.savefig("figures/2_feature_ablation_and_regret_types.png", dpi=220, facecolor="#0e1117")
plt.close()

# Fig 3: Counterfactual Decision Surface Match Moment
cal_c, cal_s, cal_con, p_lk21, gm21 = saved_2021_models
highlight = test_2021[
    (test_2021["player"].str.contains("De Jong|Busquets|Messi", na=False))
    & (test_2021["start_x"].between(58, 76))
    & (test_2021["under_pressure_flag"] == 1)
    & (test_2021["decision_regret"] > test_2021["decision_regret"].quantile(0.85))
].iloc[0]

gx = np.linspace(30, 118, 45)
gy = np.linspace(2, 78, 32)
GX, GY = np.meshgrid(gx, gy)
flat_x, flat_y = GX.ravel(), GY.ravel()

grid = pd.DataFrame({
    "start_x": highlight["start_x"], "start_y": highlight["start_y"],
    "end_x": flat_x, "end_y": flat_y,
    "under_pressure_flag": highlight["under_pressure_flag"],
    "dt_prev": highlight["dt_prev"], "same_team_prev": highlight["same_team_prev"],
    "buildup_dx": highlight["buildup_dx"], "chain_speed": highlight["chain_speed"],
})
ev_df = score_df(grid, cal_c, cal_s, cal_con, p_lk21, gm21)
ev_grid = ev_df["xVAEP"].to_numpy().reshape(GX.shape)
b_idx = int(np.argmax(ev_grid))

fig, ax = plt.subplots(figsize=(11.5, 7.2), facecolor="#0e1117")
ax.set_facecolor("#0e1117")
ax.add_patch(patches.Rectangle((0, 0), 120, 80, fill=False, edgecolor="white", lw=1.5, zorder=3))
ax.plot([60, 60], [0, 80], color="white", lw=1.2, zorder=3)
ax.add_patch(patches.Circle((60, 40), 9.15, fill=False, edgecolor="white", lw=1.2, zorder=3))
ax.add_patch(patches.Rectangle((102, 18), 18, 44, fill=False, edgecolor="white", lw=1.2, zorder=3))
ax.add_patch(patches.Rectangle((0, 18), 18, 44, fill=False, edgecolor="white", lw=1.2, zorder=3))

cf = ax.contourf(GX, GY, ev_grid, levels=25, cmap="magma", alpha=0.88, zorder=1)
cbar = plt.colorbar(cf, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Expected VAEP (xVAEP = P(comp)·ΔV_succ + (1-P(comp))·ΔV_fail)", color="white")
cbar.ax.yaxis.set_tick_params(color="white")
plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

ax.scatter(highlight["start_x"], highlight["start_y"], c="#00f5d4", s=140, edgecolors="black", zorder=5,
           label=f"Ball Carrier: {highlight['player']} (Under Pressure)")
ax.annotate("", xy=(highlight["end_x"], highlight["end_y"]), xytext=(highlight["start_x"], highlight["start_y"]),
            arrowprops=dict(arrowstyle="->", color="#ffffff", lw=2.5, ls="--"), zorder=5)
ax.scatter(highlight["end_x"], highlight["end_y"], c="#ffffff", s=85, zorder=5,
           label=f"Chosen Pass: P(comp)={highlight['p_comp']:.0%}, xVAEP={highlight['xVAEP']:+.4f}")

ax.annotate("", xy=(flat_x[b_idx], flat_y[b_idx]), xytext=(highlight["start_x"], highlight["start_y"]),
            arrowprops=dict(arrowstyle="->", color="#00f5d4", lw=3.0), zorder=6)
ax.scatter(flat_x[b_idx], flat_y[b_idx], c="#00f5d4", marker="*", s=240, edgecolors="black", zorder=6,
           label=f"Better Option ({highlight['missed_tactical_type']}): P(comp)={ev_df.iloc[b_idx]['p_comp']:.0%}, xVAEP={ev_df.iloc[b_idx]['xVAEP']:+.4f}")

ax.set_xlim(-2, 122); ax.set_ylim(-2, 82); ax.invert_yaxis(); ax.axis("off")
ax.set_title(f"Counterfactual Decision Comparison — Regret = {ev_df.iloc[b_idx]['xVAEP'] - highlight['xVAEP']:+.4f} xVAEP", color="white", fontsize=13, pad=12)
ax.legend(loc="lower left", facecolor="#161b22", edgecolor="white", labelcolor="white", fontsize=9)
plt.tight_layout()
plt.savefig("figures/3_counterfactual_decision_comparison.png", dpi=220, facecolor="#0e1117")
plt.close()

# Fig 4: All-Seasons Player Decision Quality Quadrant
fig, ax = plt.subplots(figsize=(11, 7), facecolor="#0e1117")
ax.set_facecolor("#161b22"); ax.tick_params(colors="white")
for sp in ax.spines.values(): sp.set_color("#30363d")

sc = ax.scatter(
    leaderboard["mean_regret_per100"], leaderboard["xVAEP_per100"],
    s=leaderboard["passes"] * 0.05, c=leaderboard["near_opt_rate"] * 100,
    cmap="viridis", edgecolors="white", alpha=0.9, zorder=4
)
cbar = plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Near-Optimal Decision Rate (%)", color="white")
cbar.ax.yaxis.set_tick_params(color="white")
plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

ax.axvline(leaderboard["mean_regret_per100"].median(), color="#64748b", ls="--", lw=1)
ax.axhline(leaderboard["xVAEP_per100"].median(), color="#64748b", ls="--", lw=1)
for player, r in leaderboard.iterrows():
    short = player.split()[0] + " " + player.split()[-1] if len(player.split()) > 1 else player
    ax.annotate(short, (r["mean_regret_per100"] + 0.015, r["xVAEP_per100"] + 0.01), color="white", fontsize=8.5, zorder=5)

ax.set_title("2017-2021 FC Barcelona Decision Quality: Threat Created vs. Decision Regret", color="white", fontsize=12)
ax.set_xlabel("Mean Decision Regret per 100 Passes (Lower = Fewer Missed Better Options)", color="white")
ax.set_ylabel("Mean Chosen xVAEP per 100 Passes (Higher = More Threat Created)", color="white")
plt.tight_layout()
plt.savefig("figures/4_player_decision_quality_quadrant.png", dpi=220, facecolor="#0e1117")
plt.close()

print("\nAll 4 multi-season figures saved in figures/ and CSV tables saved in results/.")