from statsbombpy import sb
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# 1. Load the 35 matches we saved in Step 1
matches = pd.read_csv("barca_2021_matches.csv")
print(f"Downloading events for all {len(matches)} Barcelona matches (takes ~30-45 seconds)...")

# 2. Download every event from each match
all_events = []
for i, row in matches.iterrows():
    mid = row["match_id"]
    ev = sb.events(match_id=mid)
    ev["match_id"] = mid
    ev["match_num"] = i + 1  # Matchday 1 to 35
    all_events.append(ev)

events = pd.concat(all_events, ignore_index=True)

# 3. Keep only FC Barcelona actions and extract (x, y) pitch coordinates
# StatsBomb pitch is 120 units long (x: 0 to 120) and 80 units wide (y: 0 to 80)
barca = events[events["team"] == "Barcelona"].copy()
barca["x"] = barca["location"].apply(lambda loc: loc[0] if isinstance(loc, list) else np.nan)
barca["y"] = barca["location"].apply(lambda loc: loc[1] if isinstance(loc, list) else np.nan)
barca["end_x"] = barca["pass_end_location"].apply(lambda loc: loc[0] if isinstance(loc, list) else np.nan)
barca["end_y"] = barca["pass_end_location"].apply(lambda loc: loc[1] if isinstance(loc, list) else np.nan)

# 4. Add "Previous Plays" context (how the ball moved in the last 2 actions of this possession)
barca["prev_dx_1"] = barca.groupby(["match_id", "possession"])["x"].diff(1).fillna(0)
barca["prev_dy_1"] = barca.groupby(["match_id", "possession"])["y"].diff(1).fillna(0)
barca["prev_dx_2"] = barca.groupby(["match_id", "possession"])["x"].diff(2).fillna(0)
barca["under_pressure"] = barca["under_pressure"].fillna(False).astype(int)

# 5. Filter for open-play passes and compute tactical geometry features
passes = barca[
    (barca["type"] == "Pass") &
    (barca["pass_type"].isna())
].dropna(subset=["x", "y", "end_x", "end_y"]).copy()

passes["completed"] = passes["pass_outcome"].isna().astype(int)
passes["dist_to_goal"] = np.hypot(120.0 - passes["x"], 40.0 - passes["y"])
passes["end_dist_to_goal"] = np.hypot(120.0 - passes["end_x"], 40.0 - passes["end_y"])
passes["pass_dist"] = np.hypot(passes["end_x"] - passes["x"], passes["end_y"] - passes["y"])
passes["pass_angle"] = np.arctan2(passes["end_y"] - passes["y"], passes["end_x"] - passes["x"])
passes["progressive_gain"] = passes["end_x"] - passes["x"]

# Keep only the clean columns we need for Machine Learning
keep_cols = [
    "id", "match_id", "match_num", "minute", "player",
    "x", "y", "end_x", "end_y",
    "prev_dx_1", "prev_dy_1", "prev_dx_2", "under_pressure",
    "dist_to_goal", "end_dist_to_goal", "pass_dist", "pass_angle", "progressive_gain",
    "completed"
]
clean_passes = passes[keep_cols].reset_index(drop=True)

# 6. Save to disk so we never have to re-download
clean_passes.to_parquet("barca_2021_passes.parquet", index=False)

print(f"\nSuccess! Extracted {len(clean_passes)} clean open-play passes.")
print(f"Overall pass completion rate: {clean_passes['completed'].mean()*100:.1f}%")
print("\nSample of your ML-ready data:")
print(clean_passes[["player", "x", "y", "end_x", "end_y", "pass_dist", "completed"]].head())