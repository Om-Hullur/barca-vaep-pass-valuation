import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from statsbombpy import sb

from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ==========================================
# 1. MULTI-SEASON DATA INGESTION (2017-2021)
# ==========================================
# StatsBomb Open Data: La Liga (competition_id = 11)
# Seasons: 2017/18 (1), 2018/19 (4), 2019/20 (42), 2020/21 (90)
SEASONS = {
    "2017/18": 1,
    "2018/19": 4,
    "2019/20": 42,
    "2020/21": 90,
}

print("Fetching multi-season FC Barcelona match list from StatsBomb...")
all_events = []

for season_label, season_id in SEASONS.items():
    matches = sb.matches(competition_id=11, season_id=season_id)
    barca_matches = matches[
        (matches["home_team"] == "Barcelona") | (matches["away_team"] == "Barcelona")
    ].sort_values("match_date")

    print(f"  {season_label}: {len(barca_matches)} Barcelona matches found")
    for _, m in barca_matches.iterrows():
        ev = sb.events(match_id=m["match_id"])
        ev["match_id"] = m["match_id"]
        ev["season"] = season_label
        ev["match_date"] = m["match_date"]
        all_events.append(ev)

events = pd.concat(all_events, ignore_index=True)
events = events.sort_values(["season", "match_date", "match_id", "period", "index"]).reset_index(drop=True)
print(f"Total raw match events loaded: {len(events):,}")

# ==========================================
# 2. VAEP TARGET LABELING (P_scores & P_concedes)
# ==========================================
# In VAEP (Decroos et al., KDD 2019), an action state S_i is labeled:
#   y_scores = 1 if the acting team scores within the next K=10 actions (same period)
#   y_concedes = 1 if the opposing team scores within the next K=10 actions (same period)

K_HORIZON = 10

def identify_goals(df):
    is_shot_goal = (df["type"] == "Shot") & (df.get("shot_outcome") == "Goal")
    is_own_goal = df["type"] == "Own Goal For"
    # Team that benefits from the goal
    goal_beneficiary = np.where(is_shot_goal, df["team"],
                       np.where(is_own_goal, df["team"], None))
    return goal_beneficiary

events["goal_team"] = identify_goals(events)

y_scores = np.zeros(len(events), dtype=int)
y_concedes = np.zeros(len(events), dtype=int)

# Group by match and period to prevent cross-half leakage
for (_, _), grp in events.groupby(["match_id", "period"], sort=False):
    idxs = grp.index.to_numpy()
    teams = grp["team"].to_numpy()
    goals = grp["goal_team"].to_numpy()
    n = len(idxs)

    for i in range(n):
        acting_team = teams[i]
        if pd.isna(acting_team):
            continue
        future_goals = goals[i + 1 : min(i + 1 + K_HORIZON, n)]
        valid_goals = [g for g in future_goals if g is not None]
        if valid_goals:
            first_goal_team = valid_goals[0]
            if first_goal_team == acting_team:
                y_scores[idxs[i]] = 1
            else:
                y_concedes[idxs[i]] = 1

events["y_scores"] = y_scores
events["y_concedes"] = y_concedes

# ==========================================
# 3. DOMAIN & TACTICAL FEATURE ENGINEERING
# ==========================================
def extract_xy(series):
    coords = series.apply(lambda v: v if isinstance(v, list) and len(v) >= 2 else [np.nan, np.nan])
    arr = np.vstack(coords.to_numpy())
    return arr[:, 0], arr[:, 1]

events["start_x"], events["start_y"] = extract_xy(events["location"])
events["end_x"], events["end_y"] = extract_xy(events.get("pass_end_location", pd.Series([None]*len(events))))

# Time & sequence dynamics
events["time_sec"] = events["minute"] * 60 + events["second"]
events["dt_prev"] = events.groupby(["match_id", "period"])["time_sec"].diff().fillna(0).clip(0, 30)
events["same_team_prev"] = (
    events["team"] == events.groupby(["match_id", "period"])["team"].shift(1)
).astype(int)

# Filter to FC Barcelona Passes with valid coordinates
passes = events[
    (events["team"] == "Barcelona")
    & (events["type"] == "Pass")
    & events["start_x"].notna()
    & events["end_x"].notna()
].copy()

passes["pass_completed"] = passes["pass_outcome"].isna().astype(int)
passes["under_pressure_flag"] = passes.get("under_pressure", pd.Series(False, index=passes.index)).fillna(False).astype(int)

# Geometric & tactical features (StatsBomb pitch: 120 x 80, opponent goal at (120, 40))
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
    "under_pressure_flag", "dt_prev", "same_team_prev",
    "is_switch", "is_into_box", "is_progressive",
]

# Temporal split: Train on 2017/18 - 2019/20, Test out-of-sample on 2020/21
train_df = passes[passes["season"] != "2020/21"].copy()
test_df = passes[passes["season"] == "2020/21"].copy()

X_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
y_train_comp = train_df["pass_completed"].to_numpy()
X_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
y_test_comp = test_df["pass_completed"].to_numpy()

print(f"\nDataset Split (Temporal Out-of-Season Validation):")
print(f"  Train (2017/18 - 2019/20): {len(train_df):,} passes")
print(f"  Test  (2020/21):           {len(test_df):,} passes")

# ==========================================
# 4. MODEL BENCHMARK: LOGREG vs LIGHTGBM vs PYTORCH
# ==========================================
# A. Logistic Regression Baseline
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logreg.fit(X_train, y_train_comp)
pred_lr = logreg.predict_proba(X_test)[:, 1]

# B. LightGBM Pass Completion Model
lgb_comp = lgb.LGBMClassifier(
    n_estimators=400,
    learning_rate=0.04,
    num_leaves=31,
    subsample_for_bin=50000,
    colsample_bytree=0.85,
    subsample=0.85,
    random_state=42,
    verbose=-1,
)
lgb_comp.fit(X_train, y_train_comp)
pred_lgb = lgb_comp.predict_proba(X_test)[:, 1]

# C. PyTorch Residual MLP
torch.manual_seed(42)
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_train)
X_te_s = scaler.transform(X_test)

class PassNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, 64)
        self.block1 = nn.Sequential(
            nn.Linear(64, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(64, 64), nn.BatchNorm1d(64)
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        h = self.act(self.in_proj(x))
        h = self.act(h + self.block1(h))
        return self.head(h).squeeze(-1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_pt = PassNet(X_tr_s.shape[1]).to(device)
optimizer = torch.optim.AdamW(model_pt.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.BCEWithLogitsLoss()

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_train_comp, dtype=torch.float32)),
    batch_size=512,
    shuffle=True,
)

model_pt.train()
for epoch in range(12):
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(model_pt(bx), by)
        loss.backward()
        optimizer.step()

model_pt.eval()
with torch.no_grad():
    pred_pt = torch.sigmoid(model_pt(torch.tensor(X_te_s).to(device))).cpu().numpy()

print("\n=== PASS COMPLETION BENCHMARK (OUT-OF-SEASON 2020/21) ===")
for name, preds in [("Logistic Regression", pred_lr), ("LightGBM", pred_lgb), ("PyTorch ResMLP", pred_pt)]:
    auc = roc_auc_score(y_test_comp, preds)
    ll = log_loss(y_test_comp, preds)
    brier = brier_score_loss(y_test_comp, preds)
    print(f"  {name:<22} | ROC-AUC: {auc:.4f} | Log-Loss: {ll:.4f} | Brier: {brier:.4f}")

# ==========================================
# 5. VAEP SCORING & CONCEDING MODELS
# ==========================================
# Train P_scores and P_concedes on state features + pass outcome
VAEP_FEATURES = FEATURE_COLS + ["pass_completed"]

lgb_scores = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=23, random_state=42, verbose=-1)
lgb_concedes = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=23, random_state=42, verbose=-1)

lgb_scores.fit(train_df[VAEP_FEATURES], train_df["y_scores"])
lgb_concedes.fit(train_df[VAEP_FEATURES], train_df["y_concedes"])

# Evaluate both realized outcome AND counterfactual (completed vs failed) on 2020/21
test_succ = test_df[FEATURE_COLS].copy()
test_succ["pass_completed"] = 1
test_fail = test_df[FEATURE_COLS].copy()
test_fail["pass_completed"] = 0

p_score_succ = lgb_scores.predict_proba(test_succ)[:, 1]
p_conc_succ = lgb_concedes.predict_proba(test_succ)[:, 1]
vaep_if_completed = p_score_succ - p_conc_succ

p_score_fail = lgb_scores.predict_proba(test_fail)[:, 1]
p_conc_fail = lgb_concedes.predict_proba(test_fail)[:, 1]
vaep_if_failed = p_score_fail - p_conc_fail

# Expected VAEP (xVAEP) of attempting the pass = p_comp * V_succ + (1 - p_comp) * V_fail
test_df["p_comp"] = pred_lgb
test_df["vaep_realized"] = np.where(test_df["pass_completed"] == 1, vaep_if_completed, vaep_if_failed)
test_df["xVAEP"] = test_df["p_comp"] * vaep_if_completed + (1.0 - test_df["p_comp"]) * vaep_if_failed
test_df["vaep_above_expected"] = test_df["vaep_realized"] - test_df["xVAEP"]

# Player Decision & Execution Leaderboard (min 300 passes in 2020/21)
leaderboard = (
    test_df.groupby("player")
    .agg(
        passes=("pass_completed", "count"),
        comp_rate=("pass_completed", "mean"),
        mean_xVAEP=("xVAEP", "mean"),
        total_VAEP=("vaep_realized", "sum"),
        VAEP_above_exp=("vaep_above_expected", "sum"),
    )
    .query("passes >= 300")
    .sort_values("total_VAEP", ascending=False)
)

print("\n=== 2020/21 BARCELONA PLAYER VAEP LEADERBOARD (MIN 300 PASSES) ===")
print(leaderboard.round(4).to_string())
leaderboard.to_csv("barca_2020_21_vaep_leaderboard.csv")

# ==========================================
# 6. COUNTERFACTUAL DECISION SURFACE PLOT
# ==========================================
# Pick a high-leverage midfield progression situation (e.g., Frenkie de Jong or Lionel Messi under pressure)
sample_candidates = test_df[
    (test_df["player"].str.contains("Messi|De Jong", na=False))
    & (test_df["start_x"].between(55, 75))
    & (test_df["start_y"].between(20, 60))
    & (test_df["under_pressure_flag"] == 1)
]
row = sample_candidates.iloc[0]

gx = np.linspace(30, 118, 45)
gy = np.linspace(2, 78, 32)
GX, GY = np.meshgrid(gx, gy)
flat_x, flat_y = GX.ravel(), GY.ravel()

grid_df = pd.DataFrame({
    "start_x": row["start_x"],
    "start_y": row["start_y"],
    "end_x": flat_x,
    "end_y": flat_y,
})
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
grid_df["is_switch"] = (np.abs(grid_df["dy"]) > 30.0).astype(int)
grid_df["is_into_box"] = ((grid_df["end_x"] >= 102.0) & (grid_df["end_y"].between(18.0, 62.0))).astype(int)
grid_df["is_progressive"] = (grid_df["goal_dist_gain"] >= 10.0).astype(int)

p_grid = lgb_comp.predict_proba(grid_df[FEATURE_COLS])[:, 1]
g_succ = grid_df[FEATURE_COLS].copy(); g_succ["pass_completed"] = 1
g_fail = grid_df[FEATURE_COLS].copy(); g_fail["pass_completed"] = 0

v_succ = lgb_scores.predict_proba(g_succ)[:, 1] - lgb_concedes.predict_proba(g_succ)[:, 1]
v_fail = lgb_scores.predict_proba(g_fail)[:, 1] - lgb_concedes.predict_proba(g_fail)[:, 1]
ev_grid = (p_grid * v_succ + (1.0 - p_grid) * v_fail).reshape(GX.shape)

best_idx = np.argmax(ev_grid)
opt_x, opt_y = flat_x[best_idx], flat_y[best_idx]

fig, ax = plt.subplots(figsize=(11, 7), facecolor="#0e1117")
ax.set_facecolor("#0e1117")

# Pitch markings
ax.add_patch(patches.Rectangle((0, 0), 120, 80, fill=False, edgecolor="white", lw=1.5, zorder=3))
ax.plot([60, 60], [0, 80], color="white", lw=1.2, zorder=3)
ax.add_patch(patches.Circle((60, 40), 9.15, fill=False, edgecolor="white", lw=1.2, zorder=3))
ax.add_patch(patches.Rectangle((102, 18), 18, 44, fill=False, edgecolor="white", lw=1.2, zorder=3))
ax.add_patch(patches.Rectangle((0, 18), 18, 44, fill=False, edgecolor="white", lw=1.2, zorder=3))

cf = ax.contourf(GX, GY, ev_grid, levels=25, cmap="magma", alpha=0.88, zorder=1)
cbar = plt.colorbar(cf, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Expected VAEP (xVAEP = P(comp)·V_succ + (1-P(comp))·V_fail)", color="white")
cbar.ax.yaxis.set_tick_params(color="white")
plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

# Ball carrier, actual pass, and optimal counterfactual pass
ax.scatter(row["start_x"], row["start_y"], c="#00f5d4", s=130, edgecolors="black", zorder=5, label=f"Ball Carrier ({row['player']})")
ax.annotate("", xy=(row["end_x"], row["end_y"]), xytext=(row["start_x"], row["start_y"]),
            arrowprops=dict(arrowstyle="->", color="#ffffff", lw=2.5, ls="--"), zorder=5)
ax.scatter(row["end_x"], row["end_y"], c="#ffffff", s=80, zorder=5, label=f"Actual Pass (xVAEP={row['xVAEP']:.4f})")

ax.annotate("", xy=(opt_x, opt_y), xytext=(row["start_x"], row["start_y"]),
            arrowprops=dict(arrowstyle="->", color="#00f5d4", lw=2.8), zorder=6)
ax.scatter(opt_x, opt_y, c="#00f5d4", marker="*", s=220, edgecolors="black", zorder=6,
           label=f"Optimal Policy Target (xVAEP={ev_grid.max():.4f})")

ax.set_xlim(-2, 122)
ax.set_ylim(-2, 82)
ax.invert_yaxis()
ax.axis("off")
ax.set_title(f"Counterfactual Pass Decision Surface — {row['player']} (Under Pressure)", color="white", fontsize=13, pad=12)
ax.legend(loc="lower left", facecolor="#161b22", edgecolor="white", labelcolor="white", fontsize=9)

plt.tight_layout()
plt.savefig("vaep_counterfactual_decision_surface.png", dpi=220, facecolor="#0e1117")
print("\nSaved: barca_2020_21_vaep_leaderboard.csv & vaep_counterfactual_decision_surface.png")