# Counterfactual Pass Decision-Making, Regret & Match Outcome Analysis in Football (2017–2021)

An end-to-end sports analytics and machine learning framework that evaluates **what the better passing decision was** across **99,138 passes (138 matches, 536,328 raw events)** from four seasons of FC Barcelona La Liga open event data (`2017/18–2020/21`), and links pass-level **Decision Regret** directly to **match winning margins** and **opponent quality**.

Instead of only scoring historical passes, this pipeline evaluates **64 realistic counterfactual pass targets** around every ball carrier (**6.34 million counterfactual pass evaluations**) using calibrated **VAEP (Valuing Actions by Estimating Probabilities)** to quantify **Decision Regret**, **Optimal Alternative Policy Targets ($\pi^*$)**, and **Near-Optimal Decision Rates**.

![Counterfactual Pass Decision Comparison](figures/3_counterfactual_decision_comparison.png)

---

## 1. Mathematical Formulation: Comparing Chosen vs. Better Decisions

For every pass $a_i$ from $(x_0, y_0)$ to $(x_1, y_1)$ in match state $S_i$:
1. **Isotonic-Calibrated Pass Completion ($\hat{p}(a_i)$):** Estimates completion probability conditioned on pass geometry, goal-angle progression, defensive pressure (`under_pressure`), and buildup tempo (`dt_prev`).
2. **Platt-Calibrated VAEP Valuation:** Following Decroos et al. (KDD 2019), we model the change in scoring versus conceding probability over a $K=10$ action horizon relative to a neutral stationary pass baseline $V(S_{i-1})$:
   $$\Delta V_{\text{succ}}(a_i) = \big(P_{\text{scores}}(S_i^+) - P_{\text{concedes}}(S_i^+)\big) - V(S_{i-1})$$
3. **Expected VAEP ($\text{xVAEP}$) & Counterfactual Policy ($\pi^*$):** Over a polar candidate grid $\mathcal{A}(S_i)$ of 64 feasible passing targets $(x', y')$ spanning radii $r \in \{8, 16, 26, 38\}\text{m}$ and 16 angles:
   $$\text{xVAEP}(x', y') = \hat{p}(x', y') \cdot \Delta V_{\text{succ}}(x', y') + \big(1 - \hat{p}(x', y')\big) \cdot \Delta V_{\text{fail}}(x', y')$$
   $$\text{Decision Regret}(a_i) = \max_{(x', y') \in \mathcal{A}(S_i)} \text{xVAEP}(x', y') - \text{xVAEP}(x_1, y_1)$$

---

## 2. Leak-Free Validation, Feature Ablation & Model Benchmarks

All multi-season evaluations use **strict leave-one-season-out cross-fitting** so no pass is ever scored by a model trained on that season.

### Out-of-Season Model Comparison (`2020/21` Test Set — 26,317 Passes)
| Model Family | ROC-AUC | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Standardized Baseline) | 0.8451 | 0.2534 | 0.0719 |
| PyTorch Residual MLP (`SiLU` + `BatchNorm` + `Dropout`) | 0.8992 | 0.2117 | 0.0607 |
| **LightGBM (Geometry + Pressure & Tempo)** | **0.9105** | **0.2001** | **0.0574** |

### Feature Ablation Study
| Feature Set | Features | ROC-AUC | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| 1. Pass Geometry Only | 11 | 0.8969 | 0.2094 | 0.0593 |
| **2. + Defensive Pressure & Tempo** | **16** | **0.9105** | **0.2001** | **0.0574** |
| 3. + Chain Speed & Empirical Zone Priors | 22 | 0.8920 | 0.2171 | 0.0620 |

![ROC and Calibration Curves](figures/1_calibration_and_roc_benchmark.png)

---

## 3. Multi-Season Decision Comparison (`2017/18–2020/21`, 99,138 Passes)

### Season-by-Season Tactical Evolution
| Season | Passes | Completion % | Chosen xVAEP / 100 | Optimal Policy xVAEP / 100 | Mean Regret / 100 | Near-Optimal Rate ($\ge 85\%$) | Primary Missed Alternative |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **2017/18** | 24,158 | 86.48% | +0.1177 | +2.6204 | **2.5274** | **3.74%** | Missed Vertical Line-Break |
| **2018/19** | 24,045 | 87.77% | +0.1097 | +2.6827 | **2.5923** | **3.51%** | Missed Vertical Line-Break |
| **2019/20** | 24,618 | 88.70% | +0.1533 | +2.9439 | **2.8066** | **3.18%** | Missed Vertical Line-Break |
| **2020/21** | 26,317 | 89.23% | +0.1160 | +3.2079 | **3.1063** | **2.93%** | Missed Vertical Line-Break |

*Tactical Finding:* Between `2017/18` and `2020/21`, Barcelona's raw pass completion climbed from `86.48%` to `89.23%`, while **Decision Regret increased by +22.9%** (`2.53` $\rightarrow$ `3.11` per 100 passes) and **Near-Optimal Decision Rate fell from `3.74%` to `2.93%`**—quantifying a measurable shift toward safe lateral circulation over high-value vertical line-breaking passes.

![Ablation and Missed Alternatives Breakdown](figures/2_feature_ablation_and_regret_types.png)

---

## 4. Match Outcomes, Winning Margin & Opponent Quality Correlations (138 Matches)

Aggregating pass-level decisions across all **138 matches (`95W – 29D – 14L`)** reveals how passing behavior drives Goal Difference ($\text{GD}$) and adapts to opponent strength.

### Statistical Correlation with Goal Difference (Winning Margin)
| Match-Level Tactical Metric | Pearson $r$ with GD | $p$-Value | Spearman $\rho$ | Significant ($p < 0.05$) |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Decision Regret / 100 Passes** | **-0.3153** | **0.0002** | **-0.2957** | **Yes** |
| Total Match Chosen xVAEP | -0.1876 | 0.0276 | -0.1825 | Yes |
| Mean Chosen xVAEP / 100 Passes | -0.1822 | 0.0324 | -0.1660 | Yes |
| Penalty Box Entry Passes | -0.1621 | 0.0574 | -0.1678 | No |
| Progressive Pass Rate (%) | +0.1266 | 0.1391 | +0.1088 | No |
| Raw Pass Completion % | +0.0828 | 0.3343 | +0.0944 | No |
| Total Pass Volume | -0.0865 | 0.3131 | -0.0877 | No |

### Tactical Breakdown by Match Outcome & Margin of Victory
| Match Outcome Bucket | Matches | Avg GD | Passes / Game | Completion % | Prog. Rate | Box Entries | Mean Regret / 100 | Near-Optimal Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Big Win ($\text{GD} \ge +3$)** | 38 | +3.76 | 711.4 | 88.50% | 23.43% | 41.2 | **2.0995** | **3.84%** |
| **Narrow Win ($\text{GD} = +1/+2$)** | 57 | +1.42 | 711.9 | 87.44% | 23.67% | 42.2 | **2.2234** | **3.97%** |
| **Draw ($\text{GD} = 0$)** | 29 | 0.00 | 726.1 | 87.36% | 22.50% | 46.1 | **2.3716** | **3.90%** |
| **Loss ($\text{GD} \le -1$)** | 14 | -1.36 | 748.1 | 88.49% | 21.98% | 47.4 | **2.5252** | **3.28%** |

*Key Insight (Score-State Effects vs. Decision Quality):* Raw pass completion (`r = +0.08, p = 0.33`) and total pass volume (`r = -0.09, p = 0.31`) do **not** significantly predict winning margins—Barcelona actually attempted more passes (`748.1`) and box entries (`47.4`) in losses when trailing late against packed low blocks. In contrast, **Mean Decision Regret / 100 Passes** is the strongest statistically significant correlate of Goal Difference (**$r = -0.3153, p = 0.0002$**), rising monotonically from **2.10** in big wins to **2.53** in losses.

![Match Outcome Correlations](figures/5_match_outcome_correlations.png)

### Tactical Shift by Opponent Quality Tier
| Opponent Quality Tier | Matches | Win Rate | Avg GD | Pressure Faced | Passes / Game | Chosen xVAEP / 100 | Mean Regret / 100 | Near-Optimal Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Top-8 / European Rivals** | 60 | 61.7% | +1.05 | **13.28%** | 682.1 | +0.1124 | 2.2552 | 4.00% |
| **2. Mid-Table Opposition** | 50 | 72.0% | +1.58 | **12.62%** | 752.8 | +0.1242 | 2.2720 | 3.55% |
| **3. Lower-Table / Relegation Fight** | 28 | 78.6% | +2.25 | **12.09%** | 734.8 | +0.1223 | **2.2047** | **4.06%** |

*Opponent Adaptation Finding:* Against Top-8 rivals, Barcelona faced **+9.8% higher pressing intensity** (`13.28%` vs. `12.09%` against lower-table sides), compressing possession volume by **~71 passes/game** (`682.1` vs. `752.8`) and reducing threat creation per 100 passes (`+0.1124` vs. `+0.1223`). Against lower-table sides, reduced pressing allowed Barcelona to achieve their lowest Decision Regret (`2.2047`) and highest Near-Optimal Decision Rate (`4.06%`).

![Opponent Quality Tactical Shift](figures/6_opponent_quality_tactical_shift.png)

---

## 5. All-Seasons (`2017–2021`) Player Decision Quality Comparison

| Player | Passes | Completion % | Chosen xVAEP / 100 | Optimal xVAEP / 100 | Mean Regret / 100 | Near-Optimal Rate | Total Chosen xVAEP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lionel Messi** | 8,463 | 79.77% | **+0.5062** | +4.3824 | 3.9099 | **4.70%** | **+42.84** |
| **Andrés Iniesta** | 1,485 | 87.07% | **+0.3251** | +3.6096 | 3.3216 | **3.37%** | **+4.83** |
| **Ivan Rakitić** | 6,236 | 89.66% | **+0.2032** | +3.0407 | 2.8652 | 2.61% | **+12.67** |
| **Jordi Alba** | 9,271 | 86.29% | **+0.1897** | +2.6093 | **2.4357** | **3.08%** | **+17.58** |
| **Sergio Busquets** | 9,116 | 90.65% | **+0.1770** | +3.2287 | 3.0670 | 1.31% | **+16.14** |
| **Ousmane Dembélé** | 2,464 | 80.19% | +0.1514 | +3.9848 | 3.8602 | **4.02%** | +3.73 |
| **Clément Lenglet** | 5,009 | 92.25% | +0.1244 | +1.8633 | **1.7509** | **3.31%** | +6.23 |
| **Gerard Piqué** | 7,567 | 92.23% | +0.1010 | +1.6579 | **1.5699** | 2.35% | +7.64 |
| **Frenkie de Jong** | 3,946 | 91.94% | +0.0555 | +3.2607 | 3.2164 | 1.24% | +2.19 |

![Player Decision Quality Quadrant](figures/4_player_decision_quality_quadrant.png)

---

## 6. Repository Structure & Quickstart

```text
├── README.md
├── step1_data.py                                   # StatsBomb open data ingestion
├── step2_features.py                               # Spatial & geometric pass feature extraction
├── step3_train_and_optimize.py                     # Baseline Expected Threat (xT) & LightGBM training
├── step4_visualize_and_tables.py                   # Initial xT calibration & pitch visualizations
├── step5_multiseason_vaep_and_decision_surface.py  # Multi-season LogReg / LightGBM / PyTorch benchmark
├── step7_calibrated_vaep.py                        # Isotonic & Platt calibrated VAEP leaderboard
├── step8_multiseason_decision_comparison.py        # Leave-one-season-out counterfactual policy engine (6.34M evals)
├── step9_match_outcome_and_opponent_analysis.py    # 138-match outcome, winning margin & opponent-tier correlations
├── figures/
│   ├── 1_calibration_and_roc_benchmark.png
│   ├── 2_feature_ablation_and_regret_types.png
│   ├── 3_counterfactual_decision_comparison.png
│   ├── 4_player_decision_quality_quadrant.png
│   ├── 5_match_outcome_correlations.png
│   └── 6_opponent_quality_tactical_shift.png
└── results/
    ├── ablation_benchmark.csv
    ├── season_by_season_decision_comparison.csv
    ├── multiseason_decision_comparison_leaderboard.csv
    ├── match_level_outcomes_and_tactics.csv
    ├── goal_difference_correlations.csv
    ├── outcome_margin_tactical_breakdown.csv
    └── opponent_quality_tactical_comparison.csv