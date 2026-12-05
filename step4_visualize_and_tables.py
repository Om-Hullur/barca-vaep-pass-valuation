import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mplsoccer import Pitch
from sklearn.calibration import calibration_curve

# 1. Load the test results from Step 3
df = pd.read_parquet("barca_2021_test_results.parquet")

# --- TABLE 1: Overall Strategy Comparison ---
# Baseline 1: Always play a safe short forward pass (10m at 0 rad)
# Baseline 2: Actual Barcelona decisions
# Ours: Risk-adjusted optimal decision (a*)
df["safe_short_x"] = np.clip(df["x"] + 10.0, 1.0, 119.0)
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
col = np.clip((df["safe_short_x"].values / 120.0 * 12).astype(int), 0, 11)
row = np.clip((df["y"].values / 80.0 * 8).astype(int), 0, 7)
df["heuristic_EV"] = 0.90 * xT_grid[row, col]

print("=== TABLE 1: STRATEGY COMPARISON (6,076 TEST PASSES) ===")
print(f"1. Fixed 10m Forward Heuristic | Mean EV: {df['heuristic_EV'].mean():.5f}")
print(f"2. Actual Player Policy        | Mean P(comp): {df['actual_prob'].mean():.3f} | Mean EV: {df['actual_EV'].mean():.5f}")
print(f"3. Counterfactual Optimizer    | Mean P(comp): {df['opt_prob'].mean():.3f} | Mean EV: {df['opt_EV'].mean():.5f}")

# --- TABLE 2: Attacking / Midfield Creators (x >= 40, min 120 passes) ---
# Filtering to midfield/attacking zone (x >= 40) avoids goalkeeper/CB bias
att = df[df["x"] >= 40.0].copy()
att["relative_efficiency"] = (att["actual_EV"] / att["opt_EV"]) * 100.0
leaders = att.groupby("player").agg(
    passes=("id", "count"),
    mean_actual_EV=("actual_EV", "mean"),
    mean_opt_EV=("opt_EV", "mean"),
    efficiency_pct=("relative_efficiency", "mean")
)
print("\n=== TABLE 2: ATTACKING-HALF DECISION EFFICIENCY (x >= 40m, min 120 passes) ===")
print(leaders[leaders["passes"] >= 120].sort_values("efficiency_pct", ascending=False).head(8).round(4))

# --- FIGURE 1: Calibration Curve (Proves ML probability reliability) ---
prob_true, prob_pred = calibration_curve(df["completed"], df["actual_prob"], n_bins=10)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
ax.plot(prob_pred, prob_true, "o-", color="#A50044", linewidth=2, label="LightGBM Policy Model (AUC = 0.9145)")
ax.set_xlabel("Predicted Pass Completion Probability")
ax.set_ylabel("Observed Pass Completion Frequency")
ax.set_title("Pass Completion Probability Calibration (Matches 27–35)")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig1_calibration.pdf")
plt.savefig("fig1_calibration.png", dpi=300)
plt.close()

# --- FIGURE 2: 2-Panel Counterfactual Pitch Case Study (High-Regret Final-Third Play) ---
# Pick a high-regret play in the attacking half where completion probability is still high (>0.75)
candidates = df[(df["x"] >= 65) & (df["x"] <= 95) & (df["opt_prob"] >= 0.78) & (df["actual_prob"] >= 0.80)]
example = candidates.sort_values("decision_regret", ascending=False).iloc[0]

pitch = Pitch(pitch_type="statsbomb", pitch_color="#f8f9fa", line_color="#333333")
fig, axs = pitch.draw(nrows=1, ncols=2, figsize=(13, 5.2))

# Left Panel: Actual Decision
pitch.arrows(example["x"], example["y"], example["end_x"], example["end_y"],
             width=2.5, headwidth=6, color="#004D98", ax=axs[0], label="Actual Pass")
pitch.scatter(example["x"], example["y"], s=140, color="#EDBB00", edgecolors="black", zorder=5, ax=axs[0])
axs[0].set_title(
    f"Actual Decision ({example['player']}, Min {int(example['minute'])})\n"
    f"P(comp)={example['actual_prob']:.2f} | xT={example['actual_xT']:.3f} | EV={example['actual_EV']:.4f}",
    fontsize=10.5, fontweight="bold"
)

# Right Panel: Optimal Counterfactual Decision
pitch.arrows(example["x"], example["y"], example["opt_end_x"], example["opt_end_y"],
             width=2.5, headwidth=6, color="#A50044", ax=axs[1], label="Optimal Counterfactual")
pitch.scatter(example["x"], example["y"], s=140, color="#EDBB00", edgecolors="black", zorder=5, ax=axs[1])
axs[1].set_title(
    f"Model-Optimal Decision (a*)\n"
    f"P(comp)={example['opt_prob']:.2f} | EV={example['opt_EV']:.4f} (+{example['decision_regret']:.4f} Gain)",
    fontsize=10.5, fontweight="bold"
)

plt.tight_layout()
plt.savefig("fig2_counterfactual_pitch.pdf")
plt.savefig("fig2_counterfactual_pitch.png", dpi=300)
plt.close()

print("\nSaved fig1_calibration.pdf/.png and fig2_counterfactual_pitch.pdf/.png successfully!")