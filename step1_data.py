from statsbombpy import sb
import pandas as pd

# 1. Pull all 35 FC Barcelona matches from La Liga 2020/21
# (competition_id = 11 is La Liga, season_id = 90 is 2020/21)
matches = sb.matches(competition_id=11, season_id=90)

# 2. Sort from Matchday 1 to Matchday 35
matches = matches.sort_values("match_date").reset_index(drop=True)

print("Total matches loaded:", len(matches))
print("\nFirst 5 matches of Barcelona's 2020/21 season:")
print(matches[["match_date", "home_team", "away_team", "home_score", "away_score"]].head())

# 3. Save the match list locally in your folder
matches.to_csv("barca_2021_matches.csv", index=False)
print("\nSaved barca_2021_matches.csv successfully!")