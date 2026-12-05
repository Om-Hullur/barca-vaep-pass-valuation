import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb

# 1. Load cached events (runs in <2 seconds)
events = pd.read_pickle("barca_events_2017_2021.pkl")

# 2. Label goal windows (K=10 actions)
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

# 3. Feature Engineering
def extract_xy(series):
    coords = series.apply(lambda v: v if isinstance(v, list) and len(v) >= 2 else [np.nan, np.nan])
    arr = np.vstack(coords.to_numpy())
    return arr[:, 0], arr[:, 1]

events["start_x"], events["start_y"] = extract_xy(events["location"])
events["end_x"], events["end_y"] = extract_xy(events.get("pass_end_location", pd.Series([None]*len(events))))
events["time_sec"] = events["minute"] * 60 + events["second"]
events["dt_prev"] = events.groupby(["match_id", "period"])["time_sec"].diff().fillna(0).clip(0, 30)
events["same_team_prev"] = (events["team"] == events.groupby(["match_id", "period"])["team"].shift(1)).astype(int)
events["prev_x"] = events.groupby(["match_id", "period"])["start_x"].shift(1).fillna(events["start_x"])
events["buildup_dx"] = events["start_x"] - events["prev_x"]

passes = events[
    (events["team"] == "Barcelona") & (events["type"] == "Pass")
    & events["start_x"].notna() & events["end_x"].notna()
].copy()

passes["pass_completed"] = passes["pass_outcome"].isna().astype(int)
passes["under_pressure_flag"] = passes.get("under_pressure", pd.Series(False, index=passes.index)).fillna(False).astype(int)

passes["dx"] = passes["end_x"] - passes["start_x"]
passes["dy"] = passes["end_y"] - passes["start_y"]
passes["pass_length"] = np.hypot(passes["dx"], passes["dy"])
passes["pass_angle"] = np.arctan2(passes["dy"], passes["dx"])
passes["start_dist_goal"] = np.hypot(120.0 - passes["start_x"], 40.0 - passes["start_y"])
passes["end_dist_goal"] = np.hypot(120.0 - passes["end_x"], 40.0 - passes["end_y"])
passes["goal_dist_gain"] = passes["start_dist_goal"] - passes["end_dist_goal"]
passes["start_angle_goal"] = np.abs(np.arctan2(40.0 - passes["start_y"], 120.0 - passes["start_x"]))
passes["end_angle_goal"] = np.abs(np.arctan2(40.0 - passes["end_y"], 120.0 - passes["end_x"]))
passes["is_switch"] = (np.abs(passes["dy"]) > 30.0).astype(int)
passes["is_into_box"] = ((passes["end_x"] >= 102.0) & (passes["end_y"].between(18.0, 62.0))).astype(int)
passes["is_progressive"] = (passes["goal_dist_gain"] >= 10.0).astype(int)

FEATURE_COLS = [
    "start_x", "start_y", "end_x", "end_y",
    "dx", "dy", "pass_length", "pass_angle",
    "start_dist_goal", "end_dist_goal", "goal_dist_gain",
    "start_angle_goal", "end_angle_goal",
    "under_pressure_flag", "dt_prev", "same_team_prev", "buildup_dx",
    "is_switch", "is_into_box", "is_progressive",
]

train_df = passes[passes["season"] != "2020/21"].copy()
test_df = passes[passes["season"] == "2020/21"].copy()

# 4. Calibrated Pass Completion Model
base_comp = lgb.LGBMClassifier(
    n_estimators=400, learning_rate=0.04, num_leaves=31,
    colsample_bytree=0.85, subsample=0.85, random_state=42, verbose=-1
)
cal_comp = CalibratedClassifierCV(base_comp, method="isotonic", cv=3)
cal_comp.fit(train_df[FEATURE_COLS], train_df["pass_completed"])
test_df["p_comp"] = cal_comp.predict_proba(test_df[FEATURE_COLS])[:, 1]

# 5. Regularized & Calibrated VAEP Models (prevents rare-event overfitting)
VAEP_FEATURES = FEATURE_COLS + ["pass_completed"]

base_scores = lgb.LGBMClassifier(
    n_estimators=90, learning_rate=0.03, max_depth=3, num_leaves=7,
    min_child_samples=50, reg_lambda=5.0, random_state=42, verbose=-1
)
base_concedes = lgb.LGBMClassifier(
    n_estimators=60, learning_rate=0.02, max_depth=2, num_leaves=4,
    min_child_samples=80, reg_lambda=10.0, random_state=42, verbose=-1
)

cal_scores = CalibratedClassifierCV(base_scores, method="sigmoid", cv=3)
cal_concedes = CalibratedClassifierCV(base_concedes, method="sigmoid", cv=3)

cal_scores.fit(train_df[VAEP_FEATURES], train_df["y_scores"])
cal_concedes.fit(train_df[VAEP_FEATURES], train_df["y_concedes"])

print("VAEP Out-of-Season Calibration (2020/21):")
print(f"  Calibrated P_comp Brier:     {brier_score_loss(test_df['pass_completed'], test_df['p_comp']):.4f}")
print(f"  Calibrated P_scores AUC:     {roc_auc_score(test_df['y_scores'], cal_scores.predict_proba(test_df[VAEP_FEATURES])[:, 1]):.4f}")
print(f"  Calibrated P_concedes AUC:   {roc_auc_score(test_df['y_concedes'], cal_concedes.predict_proba(test_df[VAEP_FEATURES])[:, 1]):.4f}")

# Single-model zero-gain baseline V(S_{i-1}): counterfactual stationary completed pass (dx=0, dy=0)
# Eliminates two-model bias so neutral sideways/backward passes have ~0 VAEP and progressive passes are positive!
def eval_state_value(df_in, completed_val):
    tmp = df_in[FEATURE_COLS].copy()
    tmp["pass_completed"] = completed_val
    return cal_scores.predict_proba(tmp)[:, 1] - cal_concedes.predict_proba(tmp)[:, 1]

zero_df = test_df[FEATURE_COLS].copy()
zero_df["end_x"] = zero_df["start_x"]
zero_df["end_y"] = zero_df["start_y"]
zero_df["dx"] = 0.0
zero_df["dy"] = 0.0
zero_df["pass_length"] = 0.0
zero_df["pass_angle"] = 0.0
zero_df["end_dist_goal"] = zero_df["start_dist_goal"]
zero_df["goal_dist_gain"] = 0.0
zero_df["end_angle_goal"] = zero_df["start_angle_goal"]
zero_df["is_switch"] = 0
zero_df["is_into_box"] = ((zero_df["end_x"] >= 102.0) & (zero_df["end_y"].between(18.0, 62.0))).astype(int)
zero_df["is_progressive"] = 0

v_base = eval_state_value(zero_df, 1)
dv_succ = eval_state_value(test_df, 1) - v_base
dv_fail = eval_state_value(test_df, 0) - v_base

test_df["vaep_realized"] = np.where(test_df["pass_completed"] == 1, dv_succ, dv_fail)
test_df["xVAEP"] = test_df["p_comp"] * dv_succ + (1.0 - test_df["p_comp"]) * dv_fail
test_df["vaep_above_expected"] = test_df["vaep_realized"] - test_df["xVAEP"]

leaderboard = (
    test_df.groupby("player")
    .agg(
        passes=("pass_completed", "count"),
        comp_rate=("pass_completed", "mean"),
        xVAEP_per100=("xVAEP", lambda s: s.mean() * 100),
        total_VAEP=("vaep_realized", "sum"),
        VAEP_above_exp=("vaep_above_expected", "sum"),
    )
    .query("passes >= 300")
    .sort_values("total_VAEP", ascending=False)
)

print("\n=== 2020/21 BARCELONA PLAYER VAEP LEADERBOARD (MIN 300 PASSES) ===")
print(leaderboard.round(4).to_string())
leaderboard.to_csv("barca_2020_21_vaep_leaderboard.csv")

# 6. Counterfactual Decision Surface Plot
sample_candidates = test_df[
    (test_df["player"].str.contains("Messi", na=False))
    & (test_df["start_x"].between(62, 78))
    & (test_df["start_y"].between(22, 58))
    & (test_df["under_pressure_flag"] == 1)
]
row = sample_candidates.iloc[0]

gx = np.linspace(30, 118, 45)
gy = np.linspace(2, 78, 32)
GX, GY = np.meshgrid(gx, gy)
flat_x, flat_y = GX.ravel(), GY.ravel()

grid_df = pd.DataFrame({"start_x": row["start_x"], "start_y": row["start_y"], "end_x": flat_x, "end_y": flat_y})
grid_df["dx"] = grid_df["end_x"] - grid_df["start_x"]
grid_df["dy"] = grid_df["end_y"] - grid_df["start_y"]
grid_df["pass_length"] = np.hypot(grid_df["dx"], grid_df["dy"])
grid_df["pass_angle"] = np.arctan2(grid_df["dy"], grid_df["dx"])
grid_df["start_dist_goal"] = row["start_dist_goal"]
grid_df["end_dist_goal"] = np.hypot(120.0 - grid_df["end_x"], 40.0 - grid_df["end_y"])
grid_df["goal_dist_gain"] = grid_df["start_dist_goal"] - grid_df["end_dist_goal"]
grid_df["start_angle_goal"] = row["start_angle_goal"]
grid_df["end_angle_goal"] = np.abs(np.arctan2(40.0 - grid_df["end_y"], 120.0 - grid_df["end_x"]))
grid_df["under_pressure_flag"] = row["under_pressure_flag"]
grid_df["dt_prev"] = row["dt_prev"]
grid_df["same_team_prev"] = row["same_team_prev"]
grid_df["buildup_dx"] = row["buildup_dx"]
grid_df["is_switch"] = (np.abs(grid_df["dy"]) > 30.0).astype(int)
grid_df["is_into_box"] = ((grid_df["end_x"] >= 102.0) & (grid_df["end_y"].between(18.0, 62.0))).astype(int)
grid_df["is_progressive"] = (grid_df["goal_dist_gain"] >= 10.0).astype(int)

p_grid = cal_comp.predict_proba(grid_df[FEATURE_COLS])[:, 1]
v_base_row = float(eval_state_value(pd.DataFrame([zero_df.loc[row.name]]), 1)[0])
dv_s = eval_state_value(grid_df, 1) - v_base_row
dv_f = eval_state_value(grid_df, 0) - v_base_row
ev_grid = (p_grid * dv_s + (1.0 - p_grid) * dv_f).reshape(GX.shape)

best_idx = np.argmax(ev_grid)
opt_x, opt_y = flat_x[best_idx], flat_y[best_idx]

fig, ax = plt.subplots(figsize=(11, 7), facecolor="#0e1117")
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

ax.scatter(row["start_x"], row["start_y"], c="#00f5d4", s=130, edgecolors="black", zorder=5, label=f"Ball Carrier ({row['player']})")
ax.annotate("", xy=(row["end_x"], row["end_y"]), xytext=(row["start_x"], row["start_y"]),
            arrowprops=dict(arrowstyle="->", color="#ffffff", lw=2.5, ls="--"), zorder=5)
ax.scatter(row["end_x"], row["end_y"], c="#ffffff", s=80, zorder=5, label=f"Actual Pass (xVAEP={row['xVAEP']:.4f})")
ax.annotate("", xy=(opt_x, opt_y), xytext=(row["start_x"], row["start_y"]),
            arrowprops=dict(arrowstyle="->", color="#00f5d4", lw=2.8), zorder=6)
ax.scatter(opt_x, opt_y, c="#00f5d4", marker="*", s=220, edgecolors="black", zorder=6,
           label=f"Optimal Policy Target (xVAEP={ev_grid.max():.4f})")

ax.set_xlim(-2, 122); ax.set_ylim(-2, 82); ax.invert_yaxis(); ax.axis("off")
ax.set_title(f"Counterfactual Pass Decision Surface — {row['player']} (Under Pressure)", color="white", fontsize=13, pad=12)
ax.legend(loc="lower left", facecolor="#161b22", edgecolor="white", labelcolor="white", fontsize=9)
plt.tight_layout()
plt.savefig("vaep_counterfactual_decision_surface.png", dpi=220, facecolor="#0e1117")
print("\nSaved calibrated leaderboard & plot.")