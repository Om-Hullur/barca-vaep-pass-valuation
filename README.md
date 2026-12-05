# Counterfactual Pass Valuation & Decision-Making in Football (VAEP + xT)

An end-to-end sports analytics and machine learning pipeline that evaluates pass completion probability, risk-adjusted **VAEP (Valuing Actions by Estimating Probabilities)**, and **counterfactual pass decision surfaces** across **99,138 passes (138 matches, 536,328 raw events)** from four seasons of FC Barcelona La Liga open event data (`2017/18–2020/21`).

![Counterfactual Pass Decision Surface](vaep_counterfactual_decision_surface.png)

---

## 1. Problem Formulation

Evaluating passing quality in football requires separating **decision selection** from **technical execution**:
1. **Pass Completion Probability ($\hat{p}(a_i)$):** Estimates the probability that a pass from $(x_0, y_0)$ to $(x_1, y_1)$ succeeds given geometric progression, angle to goal, defensive pressure (`under_pressure`), buildup tempo (`dt_prev`), and switch-of-play flags.
2. **Calibrated Action Valuation ($\text{VAEP}$):** Following Decroos et al. (KDD 2019), we estimate the change in probability of scoring versus conceding within a $K=10$ action horizon:
   $$\text{VAEP}(a_i) = \Delta P_{\text{scores}}(S_i) - \Delta P_{\text{concedes}}(S_i)$$
3. **Expected VAEP ($\text{xVAEP}$) & Counterfactual Decision Surface:** For any candidate target coordinate $(x', y')$ on the pitch, we compute the risk-weighted expected payoff:
   $$\text{xVAEP}(x', y') = \hat{p}(x', y') \cdot \Delta V_{\text{success}}(x', y') + \big(1 - \hat{p}(x', y')\big) \cdot \Delta V_{\text{fail}}(x', y')$$
   Evaluating this policy surface across a $45 \times 32$ pitch grid identifies optimal progressive passing lanes and quantifies **VAEP Above Expectation** ($\text{VAEP}_{\text{realized}} - \text{xVAEP}$).

---

## 2. Temporal Out-of-Season Validation & Model Benchmarks

To eliminate match-level data leakage, all models are trained strictly on **2017/18–2019/20 (72,821 passes)** and evaluated out-of-season on **2020/21 (26,317 passes)**.

### Pass Completion Model Comparison (`2020/21` Test Set)
| Model | ROC-AUC | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Standardized Baseline) | 0.8451 | 0.2534 | 0.0719 |
| PyTorch Residual MLP (`SiLU` + `BatchNorm` + `Dropout`) | 0.8992 | 0.2117 | 0.0607 |
| **LightGBM (Gradient Boosted Trees)** | **0.9109** | **0.1999** | **0.0574** |
| **Isotonic-Calibrated LightGBM** | **0.9109** | **—** | **0.0573** |

### Calibrated VAEP Sub-Models (`2020/21` Test Set)
| Target Sub-Model ($K=10$ Action Window) | Calibration | Out-of-Season ROC-AUC |
| :--- | :---: | :---: |
| $P_{\text{scores}}$ (Scoring Probability) | Platt (`sigmoid`, 3-fold CV) | **0.8441** |
| $P_{\text{concedes}}$ (Conceding Probability) | Platt (`sigmoid`, 3-fold CV) | **0.6464** |

---

## 3. 2020/21 FC Barcelona Player Pass Valuation Leaderboard (Min. 300 Passes)

| Player | Passes | Completion % | xVAEP / 100 | Total VAEP | VAEP Above Expected |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Lionel Messi** | 2,417 | 82.29% | +0.4737 | **+13.35** | **+1.90** |
| **Jordi Alba** | 2,815 | 85.58% | +0.2604 | **+8.64** | **+1.31** |
| **Sergio Busquets** | 2,534 | 91.75% | +0.2095 | **+6.27** | **+0.96** |
| **Clément Lenglet** | 2,215 | 93.05% | +0.1411 | **+3.55** | **+0.43** |
| **Óscar Mingueza** | 1,482 | 92.44% | +0.1458 | **+2.13** | -0.03 |
| **Miralem Pjanić** | 675 | 91.41% | +0.1543 | **+1.22** | +0.18 |
| **Frenkie de Jong** | 2,583 | 91.75% | -0.0014 | **+0.51** | +0.55 |

*Key Tactical Finding:* Lionel Messi exhibits the lowest pass completion rate among high-volume starters (`82.29%`) due to high-difficulty line-breaking passes into the final third, yet generates the highest **Total VAEP (`+13.35`)** and **VAEP Above Expected (`+1.90`)**—demonstrating superior risk-reward trade-off selection.

---

## 4. Repository Structure & Quickstart

```text
├── step1_xT_baseline.py                         # 12x8 Expected Threat (xT) grid & spatial baseline
├── step5_multiseason_vaep_and_decision_surface.py # Multi-season ingestion & LogReg / LightGBM / PyTorch benchmark
├── step7_calibrated_vaep.py                     # Isotonic & Platt calibrated VAEP + counterfactual policy surface
├── barca_2020_21_vaep_leaderboard.csv           # Full player-level VAEP & xVAEP evaluation table
└── vaep_counterfactual_decision_surface.png     # Continuous pitch expected-value surface visualization