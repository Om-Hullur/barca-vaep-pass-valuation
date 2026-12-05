# Counterfactual Pass Decision-Making & Regret Analysis in Football (2017–2021)

An end-to-end sports analytics and machine learning framework that evaluates **what the better passing decision was** across **99,138 passes (138 matches, 536,328 raw events)** from four seasons of FC Barcelona La Liga open event data (`2017/18–2020/21`).

Instead of only scoring historical passes, this pipeline evaluates **64 realistic counterfactual pass targets** around every ball carrier (**6.34 million counterfactual pass evaluations**) using calibrated **VAEP (Valuing Actions by Estimating Probabilities)** to quantify **Decision Regret**, **Optimal Alternative Policy Targets ($\pi^*$)**, and **Near-Optimal Decision Rates** across seasons and players.

![Counterfactual Pass Decision Comparison](figures/3_counterfactual_decision_comparison.png)

---

## 1. Mathematical Formulation: Comparing Chosen vs. Better Decisions

For every pass $a_i$ from $(x_0, y_0)$ to $(x_1, y_1)$ in match state $S_i$:
1. **Isotonic-Calibrated Pass Completion ($\hat{p}(a_i)$):** Estimates the probability of completion conditioned on pass geometry, goal-angle progression, defensive pressure (`under_pressure`), and buildup tempo (`dt_prev`).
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

*Ablation Insight:* Adding defensive pressure (`under_pressure`) and inter-event tempo (`dt_prev`) yields a **+0.0136 ROC-AUC** gain over pure spatial geometry, whereas coarse empirical $12\times 8$ zone priors degrade out-of-season generalization due to spatial overfitting.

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

*Tactical Finding:* Between `2017/18` and `2020/21`, Barcelona's raw pass completion climbed from `86.48%` to `89.23%`, while **Decision Regret increased by +22.9%** (`2.53` $\rightarrow$ `3.11` per 100 passes) and **Near-Optimal Decision Rate fell from `3.74%` to `2.93%`**—quantifying a measurable shift toward safe lateral recycling over high-value vertical line-breaking passes.

![Ablation and Missed Alternatives Breakdown](figures/2_feature_ablation_and_regret_types.png)

---

## 4. All-Seasons (`2017–2021`) Player Decision Quality Comparison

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

## 5. Repository Structure & Quickstart

```text
├── README.md
├── step1_data.py                                   # StatsBomb open data ingestion
├── step2_features.py                               # Spatial & geometric pass feature extraction
├── step3_train_and_optimize.py                     # Baseline Expected Threat (xT) & LightGBM training
├── step4_visualize_and_tables.py                   # Initial xT calibration & pitch visualizations
├── step5_multiseason_vaep_and_decision_surface.py  # Multi-season LogReg / LightGBM / PyTorch benchmark
├── step7_calibrated_vaep.py                        # Isotonic & Platt calibrated VAEP leaderboard
├── step8_multiseason_decision_comparison.py        # Leave-one-season-out counterfactual policy engine (6.34M evals)
├── figures/
│   ├── 1_calibration_and_roc_benchmark.png
│   ├── 2_feature_ablation_and_regret_types.png
│   ├── 3_counterfactual_decision_comparison.png
│   └── 4_player_decision_quality_quadrant.png
└── results/
    ├── ablation_benchmark.csv
    ├── season_by_season_decision_comparison.csv
    └── multiseason_decision_comparison_leaderboard.csv