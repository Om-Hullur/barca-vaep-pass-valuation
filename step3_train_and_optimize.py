import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

# 1. Load the clean Barcelona passes from Step 2
df = pd.read_parquet("barca_2021_passes.parquet")

# 2. Split into Training (first 26 matches) and Testing (final 9 matches)
train_df = df[df["match_num"] <= 26].copy()
test_df = df[df["match_num"] > 26].copy()
print(f"Training on {len(train_df)} passes (Matches 1-26)")
print(f"Testing on {len(test_df)} passes (Matches 27-35)")

# 3. Train LightGBM model to predict pass completion probability
features = [
    "x", "y", "end_x", "end_y",
    "prev_dx_1", "prev_dy_1", "prev_dx_2", "under_pressure",
    "dist_to_goal", "end_dist_to_goal", "pass_dist", "pass_angle", "progressive_gain"
]

model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    verbose=-1
)
model.fit(train_df[features], train_df["completed"])

# Check how accurate our model is on the unseen last 9 matches
test_probs = model.predict_proba(test_df[features])[:, 1]
print(f"\nModel ROC-AUC Score on Unseen Matches: {roc_auc_score(test_df['completed'], test_probs):.4f}")
print(f"Model Log-Loss on Unseen Matches: {log_loss(test_df['completed'], test_probs):.4f}")

# 4. Standard 12x8 Expected Threat (xT) Grid (higher value = higher chance of scoring from that zone)
xT_grid = np.array([
    [0.0063, 0.0077, 0.0084, 0.0094, 0.0108, 0.0127, 0.0155, 0.0197, 0.0261, 0.0365, 0.0545, 0.0885],
    [0.0075, 0.0088, 0.0098, 0.0111, 0.0129, 0.0155, 0.0193, 0.0252, 0.0345, 0.0504, 0.0801, 0.1410],
    [0.0085, 0.0099, 0.0111, 0.0127, 0.0150, 0.0183, 0.0233, 0.0312, 0.0444, 0.0685, 0.1180, 0.2350],
    [0.0091, 0.0106, 0.0120, 0.0138, 0.0164, 0.0202, 0.0261, 0.0357, 0.0522, 0.0840, 0.1550, 0.3400],
    [0.0091, 0.0106, 0.0120, 0.0138, 0.0164, 0.0202, 0.0261, 0.0357, 0.0522, 0.0840, 0.1550, 0.3400],
    [0.0085, 0.0099, 0.0111, 0.0127, 0.0150, 0.0183, 0.0233, 0.0312, 0.0444, 0.0685, 0.1180, 0.2350],
    [0.0075, 0.0088, 0.0098, 0.0111, 0.0129, 0.0155, 0.0193, 0.0252, 0.0345, 0.0504, 0.0801, 0.1410],
    [0.0063, 0.0077, 0.0084, 0.0094, 0.0108, 0.0127, 0.0155, 0.0197, 0.0261, 0.0365, 0.0545, 0.0885]
])

def get_xT(x, y):
    col = np.clip((x / 120.0 * 12).astype(int), 0, 11)
    row = np.clip((y / 80.0 * 8).astype(int), 0, 7)
    return xT_grid[row, col]

# 5. Simulate 16 candidate passes per situation on the test set & find the optimal decision
angles = np.linspace(-np.pi, np.pi, 8, endpoint=False)
distances = [10.0, 24.0]  # Short combination pass vs. line-breaking progressive pass

test_df = test_df.reset_index(drop=True)
test_df["actual_prob"] = test_probs
test_df["actual_xT"] = get_xT(test_df["end_x"].values, test_df["end_y"].values)
test_df["actual_EV"] = test_df["actual_prob"] * test_df["actual_xT"]

best_ev = np.zeros(len(test_df))
best_end_x = np.zeros(len(test_df))
best_end_y = np.zeros(len(test_df))
best_prob = np.zeros(len(test_df))

# Evaluate all 16 counterfactual options across every test pass
for ang in angles:
    for dist in distances:
        cand = test_df[features].copy()
        cand["end_x"] = np.clip(cand["x"] + dist * np.cos(ang), 1.0, 119.0)
        cand["end_y"] = np.clip(cand["y"] + dist * np.sin(ang), 1.0, 79.0)
        cand["end_dist_to_goal"] = np.hypot(120.0 - cand["end_x"], 40.0 - cand["end_y"])
        cand["pass_dist"] = np.hypot(cand["end_x"] - cand["x"], cand["end_y"] - cand["y"])
        cand["pass_angle"] = np.arctan2(cand["end_y"] - cand["y"], cand["end_x"] - cand["x"])
        cand["progressive_gain"] = cand["end_x"] - cand["x"]

        p_succ = model.predict_proba(cand)[:, 1]
        ev = p_succ * get_xT(cand["end_x"].values, cand["end_y"].values)

        improve = ev > best_ev
        best_ev = np.where(improve, ev, best_ev)
        best_end_x = np.where(improve, cand["end_x"], best_end_x)
        best_end_y = np.where(improve, cand["end_y"], best_end_y)
        best_prob = np.where(improve, p_succ, best_prob)

test_df["opt_EV"] = best_ev
test_df["opt_end_x"] = best_end_x
test_df["opt_end_y"] = best_end_y
test_df["opt_prob"] = best_prob
test_df["decision_regret"] = test_df["opt_EV"] - test_df["actual_EV"]

test_df.to_parquet("barca_2021_test_results.parquet", index=False)

print("\n=== DECISION OPTIMIZATION RESULTS (MATCHES 27-35) ===")
print(f"Average Actual Pass Expected Value (EV):  {test_df['actual_EV'].mean():.5f}")
print(f"Average Optimal Pass Expected Value (EV): {test_df['opt_EV'].mean():.5f}")
print(f"Average Threat Gain per Decision:        +{(test_df['opt_EV'].mean() - test_df['actual_EV'].mean()):.5f}")
print("\nTop 5 Players with Lowest Decision Regret (Best Decision Makers, min 150 passes):")
summary = test_df.groupby("player").agg(
    passes=("id", "count"),
    avg_regret=("decision_regret", "mean"),
    avg_actual_EV=("actual_EV", "mean")
)
print(summary[summary["passes"] >= 150].sort_values("avg_regret").head(5))