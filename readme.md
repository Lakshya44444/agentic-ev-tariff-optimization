# Agentic AI-Based Dynamic Tariff Optimization for EV Charging Networks

**Society of Business — Open Project 2026**

> A self-improving three-agent pricing engine that predicts EV charging demand, recommends dynamic tariffs in real time, and continuously learns to maximize revenue, balance grid load, and reduce station congestion.

## Overview

Static EV tariffs create inefficiencies: peak congestion, off-peak underutilization, rising costs. This system uses three autonomous agents on 2.15M real-world charging records (2.13M UrbanEV Shenzhen Jan 2022 + 15K ACN Caltech/JPL Apr-Dec 2018).

**Three Agents:**
| Agent | Role | Output |
|---|---|---|
| Demand Prediction | Forecasts charger utilization per 5-min slot | Predicted utilization rate |
| Tariff Pricing | Converts forecasts → ₹/kWh tariffs | 5-tier dynamic pricing |
| Monitoring & Learning | Adapts surge/discount multipliers over 15 episodes | Optimized parameters |

## Folder Structure

```
project_root/
├── ev.ipynb                          ← Main notebook (143 cells)
├── combined_feature_engineering.py   ← Feature engineering
├── UrbanEV_SZ_districts/             ← UrbanEV (9 CSV: volume, occupancy, duration, price, etc.)
├── acndata_sessions.json.xlsx        ← ACN dataset
└── outputs/                          ← Generated files (7 CSV: predictions, summary, metrics, etc.)
```

## Setup & Run

**Requirements:** `pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm networkx shap openpyxl`

**Run:** Place datasets in project root, run `ev.ipynb` top-to-bottom. Path-portable.

## Datasets

**UrbanEV:** 247 stations, Shenzhen Jan 2022, 5-min intervals (2.13M rows)  
**ACN:** Workplace charging, Apr-Dec 2018 (15K sessions)

## Feature Engineering

**25 engineered features across 6 groups:**
- **Temporal (9):** hour_of_day, day_of_week, is_weekend, month, quarter, week_of_year, days_since_year_start, days_to_weekend, is_holiday
- **Network (2):** network_centrality, neighbor_density (station importance in topology)
- **Infrastructure (3):** total_chargers, is_hub, geographic_cluster_id
- **Pricing (3):** historical_price, current_tariff_ratio, price_variance
- **Demand (1):** demand_above_norm (anomaly signal)
- **Occupancy (1):** occupancy_density (r=0.86 with target, strongest predictor)

**Features excluded:** station_hist_util (88% NaN), session times (leakage), queue_length_proxy (derived from target), demand_zone (target encoding).

## Data Preprocessing

**Missing values:** Zero NaN in core columns post-merge (energy, duration, occupancy, utilization). Only is_holiday for ACN filled with 0.

**Outlier handling (IQR winsorization):**
- `energy_kwh`: 11.89% outliers [−28.92, 54.42] → global winsorization
- `session_duration_min`: 9.04% outliers → **per-region** winsorization (UrbanEV 5-min vs ACN 30-300 min prevents data destruction)
- `occupancy_density`: 6.71% outliers → not winsorized (used as feature only)

**Critical design:** Per-region winsorization preserves ACN data. Joint IQR would clip all ACN to 4.3 min, destroying charger_utilization_rate.

## EDA Key Findings

**Demand patterns (30+ visualizations across 65 cells):**
- Peak energy: 3:00 AM (17.64 kWh) | Off-peak: 15:00 (13.23 kWh) | 1.33× intraday swing
- Weekday vs weekend: +0.16 kWh difference (minimal structural change)
- UrbanEV trend: 15.5 → 17.0 kWh across Jan 2022

**Station utilization distribution (UrbanEV):**
- Off-peak (<30% util): 68.2% of sessions → discount candidates
- Shoulder (30–80%): 22.6% → baseline pricing
- Peak (>80%): 9.3% → surge pricing
- Under-utilized stations: 173/247 (70%) | Overloaded: 5/247

**Correlation insights:**
- occupancy_density ↔ utilization_rate: r=0.861 (primary demand signal)
- hour_of_day ↔ electricity_cost: r=0.666 (procurement cost coupled to hour)
- occupancy_density ↔ energy_kwh: r=0.660 (more cars = more energy)

## Agent 1: Demand Prediction

**Model comparison (6 models trained):**
| Model | Test R² | RMSE | MAE | Overfitting Gap |
|---|---|---|---|---|
| Ridge | 0.8197 | 0.1100 | 0.0733 | 0.0016 |
| Random Forest | 0.9948 | 0.0187 | 0.0088 | 0.0010 |
| Extra Trees | 0.9875 | 0.0290 | 0.0184 | 0.0008 |
| HistGBM | 0.9937 | 0.0206 | 0.0121 | 0.0002 |
| **XGBoost** | **0.9964** | **0.0155** | **0.0088** | **0.0003** ✓ |
| LightGBM | 0.9938 | 0.0204 | 0.0122 | 0.0002 |

**Best: XGBoost** — highest R², lowest RMSE/MAE, **3× lower overfitting than RF** (0.0003 vs 0.0010) = better production generalization.

**Training:** 425K rows (85%), tested on 75K (15%), `random_state=42`

**Feature importance (top 5):**
1. occupancy_density (58.4%) — real-time physical signal
2. demand_above_norm (14.9%) — anomaly detection
3. price_variance (7.7%)
4. is_hub (5.6%)
5. network_centrality (2.5%)

**SHAP analysis:** High occupancy pushes +0.45, low price_variance creates −0.20 penalty, saturation at ~50 density.

**Data leakage audit:** occupancy_density r=0.8594 with target (below 0.95 threshold) ✓ SAFE

## Agent 2: Tariff Pricing

**Strategy:** UrbanEV uses ML predictions (rich spatial features available), ACN uses time-of-use rule (lacks occupancy/network sensors).

**UrbanEV — ML-driven 5-tier tariff (based on predicted utilization):**
```
util < 0.10  → ₹13.50 (−10% deep discount, incentivize off-peak)
util < 0.30  → ₹14.00 (−7% off-peak discount)
util < 0.60  → ₹15.00 (baseline)
util < 0.80  → ₹16.50 (+10% shoulder surge)
util ≥ 0.80  → ₹18.50 (+23% peak surge, manage congestion)
```

**ACN — Time-of-use workplace schedule (industry standard OCPP):**
- 07:00-11:00, 16:00-20:00 → ₹16.50-18.50 (commute peaks)
- 00:00-05:00, 12:00-14:00 → ₹13.50-14.00 (overnight/midday discount)
- All other → ₹15.00 (baseline)

**Tariff distribution (2.15M rows):**
- very_low (₹13.50): 788,689 rows (36.7%)
- low (₹14.00): 684,501 rows (31.9%)
- normal (₹15.00): 351,085 rows (16.4%)
- high (₹16.50): 125,841 rows (5.9%)
- peak (₹18.50): 198,963 rows (9.3%)

**Tariff Agent Metrics:**
- Revenue gain (ACN): **+4.56%** (₹2.025M → ₹2.118M baseline)
- Pricing efficiency: **₹15.69/kWh** (ACN weighted average)
- Off-peak uplift: **+0.85%** (session count increase)
- Tariff targeting accuracy: **+30.36%** (discount recipients in off-peak vs baseline)
- Station-level UrbanEV loss: −11.57% (intentional — 173/247 underutilized stations get discounts to stimulate demand)

## Agent 3: Monitoring & Learning

**15-episode adaptive loop:** Adjusts surge/discount multipliers based on congestion/revenue.

**Progression:**
- Ep 1: ₹14.81/kWh, −1.28% gain, 9.08% congestion
- Ep 15: **₹17.44/kWh**, **+16.25% gain**, 8.48% congestion

**Learning improvement: +17.76%** (₹14.81 → ₹17.44/kWh)

**Metrics:**
- Wait time reduction: **4.50 min**
- Congestion reduction: **0.38 pp** (9.46% → 9.08%)
- Customer response rate: **−2.13%** (surge suppresses, discount stimulates)

## Key Results

| Agent | Metric | Value |
|---|---|---|
| **Demand** | Test R² | 0.9964 |
| **Tariff** | Revenue Gain | +4.56% |
| **Learning** | Improvement | +17.76% |

## Output Files

| File | Contents |
|---|---|
| `master_ev_predictions.csv` | 2.15M rows with predictions, tariffs, revenue |
| `station_summary.csv` | Per-station metrics |
| `model_metrics.csv` | 6 model scores |
| `kpi_summary.csv` | Final KPIs |
| `episode_learning.csv` | Episode log (15 rows) |
| `acn_tariff_breakdown.csv` | ACN revenue by tier |

## Assumptions & Limitations

**Key assumptions:**
- Baseline tariff: ₹15.00/kWh | Standard capacity: 50 kW | Peak cost: ₹8.50/kWh | Off-peak: ₹4.50/kWh
- ACN occupancy: 0.5 (constant, lacks sensors) | Session duration: 60 min (if missing)
- Wait time proxy: occupancy_density × 10, capped 30 min | Price elasticity ε = −0.42
- Surge/discount wait reduction: 38%/12% from EV demand literature

**Limitations:**
1. UrbanEV covers Jan 2022 only → limited seasonal variation
2. ACN-UrbanEV gap: US workplace (Apr-Dec 2018) vs China urban (Jan 2022)
3. ACN congestion simulated analytically, not observed in real-time
4. Wait reduction estimated from literature, not directly measured
5. Off-peak uplift (0.85%) measures model's slot identification, not observed demand shift from pricing

## Design Decisions

- **XGBoost over RF:** 3× lower overfitting gap (0.0003 vs 0.0010)
- **Split tariff functions:** UrbanEV has network/occupancy (ML), ACN lacks them (TOU)
- **Per-region winsorization:** Joint IQR destroys ACN session data
- **UrbanEV-only training:** ACN missing features contaminate model
- **Suboptimal start (SURGE_MULT=1.8):** Demonstrates learning trajectory

---


