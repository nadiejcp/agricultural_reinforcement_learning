# Agricultural Reinforcement Learning: Precision Crop Recommendation & Rotation Optimization

An end-to-end **Precision Agriculture Decision Support System** that combines **Supervised Biophysical Yield Surrogates (XGBoost)**, **Bayesian Commodity Price Forecasting (Meta Prophet)**, **Agronomic Relational Databases (MySQL)**, and **Action-Masked Deep Reinforcement Learning (Stable-Baselines3 DQN)** inside a custom **Gymnasium** environment (`CropRecommendationEnv`).

The agent learns multi-season crop rotation policies over a **36-month planning horizon**, maximizing net economic profit per month while respecting pedoclimatic weather constraints, crop phenology cycles, and dynamic soil macronutrient ($N, P, K$) depletion.

---

## Table of Contents

1. [System Architecture & Overview](#1-system-architecture--overview)
2. [Repository Structure](#2-repository-structure)
3. [Markov Decision Process (MDP) & Environment Dynamics](#3-markov-decision-process-mdp--environment-dynamics)
   - [State Space ($d = 27$)](#31-state-space-d--27)
   - [Action Space & Action Masking](#32-action-space--action-masking)
   - [Transition Dynamics & Soil Nutrient Depletion](#33-transition-dynamics--soil-nutrient-depletion)
   - [Agronomic Fertilizer & Cost Formulation](#34-agronomic-fertilizer--cost-formulation)
   - [Economic Reward Function](#35-economic-reward-function)
4. [Machine Learning Subsystems](#4-machine-learning-subsystems)
   - [Biophysical Yield Surrogate (`XGBRegressor`)](#41-biophysical-yield-surrogate-xgbregressor)
   - [Market Price Forecaster (`Prophet`)](#42-market-price-forecaster-prophet)
   - [Action-Masked Deep Q-Network (`ActionMaskedDQN`)](#43-action-masked-deep-q-network-actionmaskeddqn)
5. [Relational Database Schema (MySQL)](#5-relational-database-schema-mysql)
6. [Installation & Setup](#6-installation--setup)
7. [Usage Guide](#7-usage-guide)
8. [Evaluation, Telemetry & Visual Audits](#8-evaluation-telemetry--visual-audits)
9. [Data Sources & Academic References](#9-data-sources--academic-references)

---

## 1. System Architecture & Overview

```mermaid
flowchart TD
  subgraph DataLayer["1. Data & Knowledge Layer"]
    DB[("MySQL Database\n(Crops, Weather Limits, NPK, Fertilizers)")]
    RAW_YIELD["Historical Agronomic Dataset\n(10,000 Records)"]
    RAW_PRICE["Ecuador MAG Producer Prices\n(2016–2026, 16,748 Records)"]
  end

  subgraph Surrogates["2. Predictive Simulation Engines"]
    XGB["Biophysical Yield Surrogate\n(XGBoost Regressor + Preprocessor)"]
    PROPHET["Commodity Price Forecasters\n(5 Crop-Specific Prophet Models)"]
  end

  subgraph GymEnv["3. Gymnasium Environment (CropRecommendationEnv)"]
    STATE["27-D State Vector\n(Soil, Irrigation, Crop, NPK, Weather)"]
    MASK["Feasibility Action Mask\n(Remaining Horizon + Weather Bounds)"]
    STEP["Step Engine (36-Month Horizon)\n• Yield Inference\n• Prophet Price Lookup\n• Fertilizer Cost (Urea, DAP, MOP)\n• Soil NPK Depletion"]
  end

  subgraph RLAgent["4. Reinforcement Learning & Audit"]
    DQN["ActionMaskedDQN Agent\n(MLP Policy, γ = 0.95)"]
    LOG["TerminationLoggerCallback\n(TensorBoard + CSV Telemetry)"]
    PLOTS["Audit Graphics Suite\n(Curves, Benchmarks, Heatmaps, Rotations)"]
  end

  RAW_YIELD --> XGB
  RAW_PRICE --> PROPHET
  DB --> GymEnv
  XGB --> STEP
  PROPHET --> STEP
  STATE --> MASK
  MASK --> DQN
  DQN -->|"Select Crop Action a ∈ {0..4}"| STEP
  STEP -->|"Next State s', Reward r, Info"| DQN
  DQN --> LOG
  LOG --> PLOTS
```

---

## 2. Repository Structure

```text
agricultural_reinforcement_learning/
├── README.md                                   # Project documentation
├── AGENTS.md                                   # Developer guidelines & coding standards
├── requirements.txt                            # Python dependencies
├── install.bat                                 # Virtual environment & dependency installer (Windows)
├── start.bat                                   # Quick launcher for train_rl_agent.py
├── train_rl_agent.py                           # Interactive CLI entrypoint (Train / Test / Graphics)
├── config/
│   ├── config.yaml                             # MySQL connection configuration
│   └── load_config.py                          # YAML configuration loader with path fallback
├── consults/
│   └── consult_database.py                     # MySQL data access layer (ConsultDatabase)
├── database/
│   ├── create.sql                              # DDL schema for crops, costs, weather, nutrients, fertilizers
│   └── insert.sql                              # Seed data (Ecuador MAG prices, FAO limits, NPK compositions)
├── data/
│   ├── raw/
│   │   ├── crop-yield.csv                      # Raw pedoclimatic & management dataset (10,000 samples)
│   │   └── mag_preciosproductor_2026junio.csv  # Historical producer prices (MAG Ecuador, 2016–2026)
│   ├── processed/
│   │   └── crop-yield-processed.csv            # Cleaned dataset for yield modeling
│   ├── precomputed_values.csv                  # Cached 36-month Prophet price forecasts ($/kg)
│   ├── X_train.pkl / X_test.pkl                # Preprocessed feature matrices
│   ├── y_train.pkl / y_test.pkl                # Target yield vectors (ton/ha)
│   ├── feature_names.pkl                       # Feature name mapping
│   ├── data_origin.txt                         # Dataset provenance URLs
│   └── references.txt                          # Agronomic literature citations (FAO, DSSAT)
├── models/
│   ├── preprocessor.pkl                        # Fitted sklearn ColumnTransformer
│   ├── xgb_regressor.pkl                       # Trained XGBoost biophysical yield surrogate
│   ├── prophet_maize.pkl                       # Serialized Prophet price model for Maize
│   ├── prophet_potato.pkl                      # Serialized Prophet price model for Potato
│   ├── prophet_rice.pkl                        # Serialized Prophet price model for Rice
│   ├── prophet_sugarcane.pkl                   # Serialized Prophet price model for Sugarcane
│   ├── prophet_wheat.pkl                       # Serialized Prophet price model for Wheat
│   └── check_points/
│       └── dqn_crop_model.pkl                  # Saved ActionMaskedDQN policy checkpoint
├── notebooks/
│   ├── 01-data_analysis.ipynb                  # Exploratory Data Analysis (EDA) & distributions
│   ├── 02-data_preprocessing.ipynb             # Feature encoding & train/test partitioning
│   ├── 03-modelling.ipynb                      # XGBoost vs. Random Forest yield benchmarking
│   ├── 04-test_model.ipynb                     # Surrogate inference & RL environment testing
│   ├── p01-price_predictor.ipynb               # Prophet time-series training & grid search tuning
│   ├── technical_keys.md                       # Yield modeling technical report
│   ├── technical_keys_prices.md                # Price forecasting technical report
│   └── images/                                 # Generated plots, distributions & RL audit graphics
├── docs/
│   ├── task1_training_and_evaluation_report.md # Formal training & evaluation report
│   └── task2_mdp_formalization_and_simulation_dynamics.md # Formal MDP specification
├── src/
│   ├── utils.py                                # Utility helpers
│   ├── agents/
│   │   └── dqn_agents.py                       # ActionMaskedDQN implementation & factory
│   ├── envs/
│   │   └── crop_env.py                         # CropRecommendationEnv (Gymnasium environment)
│   ├── simulator/
│   │   ├── yield_model.py                      # Surrogate yield wrapper (Model)
│   │   └── price_model.py                      # Prophet multi-step price wrapper (Price_Model)
│   ├── logger/
│   │   └── logger.py                           # TerminationLoggerCallback & MetricsHistoryWriter
│   └── audit_graphics/
│       └── audit_graphics.py                   # Automated training, benchmark, heatmap & rotation plots
└── tests/
    └── test_env.py                             # Self-check unit test suite for CropRecommendationEnv
```

---

## 3. Markov Decision Process (MDP) & Environment Dynamics

Implemented in [`src/envs/crop_env.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/envs/crop_env.py), `CropRecommendationEnv` simulates sequential multi-harvest planning over a **36-month horizon** (`target_months = 36`).

### 3.1 State Space ($d = 27$)

The observation space is a continuous 27-dimensional `spaces.Box(low, high, dtype=np.float32)` bounded by empirical training extrema (`data/X_train.pkl`) expanded with database weather thresholds:

| Index | Feature Key | Category | Description & Units |
| :---: | :--- | :--- | :--- |
| **0–3** | `categorical__Soil_Type_{Clay,Loamy,Sandy,Silt}` | One-Hot Soil | Soil texture classification ($\{0, 1\}$) |
| **4–7** | `categorical__Irrigation_Type_{Canal,Drip,Rainfed,Sprinkler}` | One-Hot Irrigation | Water delivery infrastructure ($\{0, 1\}$) |
| **8–12** | `categorical__Crop_Type_{Maize,Potato,Rice,Sugarcane,Wheat}` | One-Hot Crop | Active crop template indicator ($\{0, 1\}$) |
| **13** | `remainder__N` | Soil Chemistry | Available Nitrogen ($\text{kg/ha}$, $[30.0, 179.0]$) |
| **14** | `remainder__P` | Soil Chemistry | Available Phosphorus ($\text{kg/ha}$, $[15.0, 99.0]$) |
| **15** | `remainder__K` | Soil Chemistry | Available Potassium ($\text{kg/ha}$, $[20.0, 149.0]$) |
| **16** | `remainder__Soil_pH` | Soil Chemistry | Soil pH ($[4.8, 8.2]$) |
| **17** | `remainder__Soil_Moisture` | Soil Physics | Volumetric soil moisture ($\%$) |
| **18** | `remainder__Organic_Carbon` | Soil Chemistry | Soil organic carbon ($\%$) |
| **19** | `remainder__Temperature` | Meteorology | Ambient air temperature ($^\circ\text{C}$) |
| **20** | `remainder__Humidity` | Meteorology | Relative humidity ($\%$) |
| **21** | `remainder__Rainfall` | Meteorology | Annualized precipitation ($\text{mm}$) |
| **22** | `remainder__Sunlight_Hours` | Meteorology | Daily photoperiod exposure ($\text{hours/day}$) |
| **23** | `remainder__Wind_Speed` | Meteorology | Surface wind speed ($\text{km/h}$) |
| **24** | `remainder__Altitude` | Geography | Elevation above sea level ($\text{m}$) |
| **25** | `remainder__Fertilizer_Used` | Management | Baseline fertilizer rate ($\text{kg/ha}$) |
| **26** | `remainder__Pesticide_Used` | Management | Baseline pesticide rate ($\text{kg/ha}$) |

`CropRecommendationEnv.OBS_IDX` supports bidirectional lookup by index, full column name (`remainder__N`), or short name (`N`).

### 3.2 Action Space & Action Masking

The discrete action space `spaces.Discrete(5)` maps to the 5 core crops supported across both the yield and economic databases:

| Action ID | Crop Name | Growth Duration (`months_to_grow`) | Land Prep (`prep_months`) | Total Cycle (`total_cycle_months`) |
| :---: | :--- | :---: | :---: | :---: |
| **0** | **Maize** | 4 months | 1 month | **5 months** |
| **1** | **Potato** | 3 months | 1 month | **4 months** |
| **2** | **Rice** | 5 months | 1 month | **6 months** |
| **3** | **Sugarcane** | 12 months | 1 month | **13 months** |
| **4** | **Wheat** | 4 months | 1 month | **5 months** |

#### Feasibility Mask (`env.action_masks()`)
At every decision step, `action_masks()` returns a boolean vector $\mathbf{m} \in \{0, 1\}^5$ indicating which crops are valid based on two criteria:
1. **Temporal Budget Constraint:** $\text{passed\_months} + \text{total\_cycle\_months} \le 36$.
2. **Pedoclimatic Envelope Constraint (`check_weather_limits`):** Current state values for `Temperature`, `Humidity`, `Rainfall`, `Soil_pH`, and `Soil_Moisture` must fall within the crop's physiological `[v_min, v_max]` bounds:

| Crop | Temperature ($^\circ\text{C}$) | Humidity ($\%$) | Rainfall ($\text{mm}$) | Soil pH | Soil Moisture ($\%$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Maize** | $20.0 - 30.0$ | $50 - 75$ | $500 - 800$ | $5.8 - 7.0$ | $65 - 85$ |
| **Potato** | $15.0 - 20.0$ | $60 - 85$ | $400 - 700$ | $5.0 - 6.5$ | $70 - 85$ |
| **Rice** | $25.0 - 33.0$ | $70 - 85$ | $900 - 2000$ | $5.5 - 7.0$ | $95 - 100$ |
| **Sugarcane** | $24.0 - 30.0$ | $60 - 85$ | $1500 - 2500$ | $6.0 - 7.5$ | $70 - 85$ |
| **Wheat** | $15.0 - 22.0$ | $50 - 70$ | $450 - 650$ | $6.0 - 7.5$ | $60 - 80$ |

If an unmasked agent selects an action that exceeds the remaining time budget or violates weather limits, the environment penalizes the step with `reward = -1.0` and logs the failure reason (`not_enough_months` or `weather_limit_exceeded`).

### 3.3 Transition Dynamics & Soil Nutrient Depletion

When a valid crop action $a$ is executed over `total_cycle_months`:
1. **Soil Macronutrient Depletion (`update_state`):** Soil $N, P, K$ reserves (indices 13, 14, 15) are reduced proportionally to the crop's nutrient uptake target (midpoint of `min_amount` and `max_amount` from `nutrient_consumption`) and clamped to observation space bounds.
2. **Calendar Progression:**
   - `passed_months` advances by `total_cycle_months`.
   - `current_month` advances cyclically modulo 12: `(current_month - 1 + total_months) % 12 + 1`.
3. **Episode Termination:** The episode terminates (`terminated = True`) when `passed_months >= 36` or when no remaining crop can fit in the remaining months (`not np.any(self.action_masks())`).

### 3.4 Agronomic Fertilizer & Cost Formulation

The environment provides two complementary agronomic cost/consumption calculations:

1. **Market Fertilizer Replacement Cost (`get_costs`):**
   Computes the financial cost of replenishing $N, P, K$ uptake using real Ecuadorian commercial fertilizers from the database:
   - **DAP (Diammonium Phosphate, $\$0.7287/\text{kg}$):** Supplies $46\%\text{ P}$ and $18\%\text{ N}$. First satisfies the Phosphorus requirement, and credits the co-supplied Nitrogen ($18\%$) against total $N$ demand.
   - **Urea ($\$0.5435/\text{kg}$):** Supplies $46\%\text{ N}$ for the remaining Nitrogen balance.
   - **MOP (Muriate of Potash, $\$0.3865/\text{kg}$):** Supplies $60\%\text{ K}$ for the Potassium requirement.

2. **Biophysical Fertilizer Requirement (`get_fertilizer_consumption`):**
   Computes net supplemental fertilizer dosage ($\text{kg/ha}$) accounting for soil availability, organic carbon mineralization, and Fertilizer Use Efficiency ($\text{FUE}$):
   $$\text{Fertilizer Req} = \max\left(0.0, \; \frac{\text{Uptake Target} - (\text{Soil Available} \times \eta_{\text{soil}}) - \text{Organic Mineralization}}{\text{FUE}}\right)$$

### 3.5 Economic Reward Function

For a valid crop selection $a$ completing at cumulative month $t_{\text{harvest}} = \text{passed\_months} + \text{total\_cycle\_months}$:

1. **Biophysical Yield Prediction ($\text{ton/ha}$):**
   $$\hat{Y}(s, a) = \max\left(0.0, \; f_{\text{XGB}}(\phi(s, a))\right)$$
   where $\phi(s, a)$ zeroes the crop one-hot slice `s[8:13]` and sets `s[8 + a] = 1.0`.
2. **Gross Revenue ($\text{USD/ha}$):**
   $$\text{Gross Revenue} = \hat{Y}(s, a) \times 1000 \times \hat{P}_{\text{Prophet}}(a, t_{\text{harvest}})$$
   where $1000$ converts metric tons to kilograms and $\hat{P}_{\text{Prophet}}(a, t_{\text{harvest}})$ is the forecasted producer price in $\text{USD/kg}$ at month $t_{\text{harvest}}$.
3. **Net Profit & Monthly Scaled Reward:**
   $$\text{Net Profit} = \text{Gross Revenue} - \text{Fertilizer Costs}(a)$$
   $$R(s, a) = \frac{\text{Net Profit}}{\text{total\_cycle\_months} \times 100.0}$$
   Normalizing by `total_cycle_months` expresses the objective as **monthly profit rate** (preventing bias toward long-cycle crops solely due to cycle duration), and dividing by $100.0$ stabilizes Q-network Temporal Difference (TD) gradients.

---

## 4. Machine Learning Subsystems

### 4.1 Biophysical Yield Surrogate (`XGBRegressor`)

- **Wrapper:** [`src/simulator/yield_model.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/simulator/yield_model.py) (`Model`)
- **Artifacts:** `models/xgb_regressor.pkl` and `models/preprocessor.pkl`
- **Training Pipeline:** Documented in [`notebooks/02-data_preprocessing.ipynb`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/02-data_preprocessing.ipynb) and [`notebooks/03-modelling.ipynb`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/03-modelling.ipynb).
- **Hyperparameters:** `n_estimators=150`, `learning_rate=0.08`, `max_depth=6`, `objective='reg:squarederror'`.
- **Validation Performance (80/20 Split on 10,000 Records):**
  - **Test $R^2$:** `0.9981` (vs. `0.9978` for Random Forest baseline)
  - **Test RMSE:** `1.0652 ton/ha` (vs. `1.1373 ton/ha` for Random Forest)
  - **Test MAE:** `0.8486 ton/ha`

### 4.2 Market Price Forecaster (`Prophet`)

- **Wrapper:** [`src/simulator/price_model.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/simulator/price_model.py) (`Price_Model`)
- **Artifacts:** `models/prophet_{maize,potato,rice,sugarcane,wheat}.pkl` and cached 36-month table `data/precomputed_values.csv`.
- **Training Pipeline:** Documented in [`notebooks/p01-price_predictor.ipynb`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/p01-price_predictor.ipynb). Trained on 16,748 monthly producer price records from Ecuador's Ministry of Agriculture and Livestock (MAG, 2016–2026).

| Crop | MAG Product Classification | Seasonality Mode | `changepoint_prior_scale` | Test MAE ($\text{USD/kg}$) | Test RMSE ($\text{USD/kg}$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Sugarcane** | `Caña De Azúcar para Azúcar Tallo Fresco` | Additive | `0.50` | `$0.0002` | `$0.0004` |
| **Wheat** | `Trigo` | Multiplicative | `0.10` | `$0.0271` | `$0.0359` |
| **Potato** | `Papa Chaucha` | Additive | `0.50` | `$0.1156` | `$0.1575` |
| **Rice** | `Arroz Cáscara` | Multiplicative | `0.01` | `$0.0245` | `$0.0302` |
| **Maize** | `Maíz Duro Seco Húmedo y Sucio` | Additive | `0.05` | `$0.0287` | `$0.0360` |

### 4.3 Action-Masked Deep Q-Network (`ActionMaskedDQN`)

- **Implementation:** [`src/agents/dqn_agents.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/agents/dqn_agents.py)
- **Architecture:** Subclasses Stable-Baselines3 `DQN` (`MlpPolicy`, two hidden layers of 64 units with ReLU activations) and overrides both `_sample_action` and `predict` to query `env.env_method("action_masks")`:
  - **During $\epsilon$-greedy exploration:** Samples uniformly only from valid actions where `mask == True` (falling back to all actions if none are feasible).
  - **During greedy exploitation:** Sets $Q(s, a) = -\infty$ for all invalid actions (`~mask`) prior to $\arg\max_a Q(s, a)$.
- **Hyperparameters (`create_dqn_agent`):**
  - `learning_rate`: `5e-4`
  - `buffer_size`: `50_000`
  - `learning_starts`: `1_000`
  - `batch_size`: `64`
  - `gamma`: `0.95` (multi-step discounted return across the 36-month rotation horizon)
  - `target_update_interval`: `500`
  - `exploration_initial_eps`: `1.0` $\to$ `exploration_final_eps`: `0.02` (`exploration_fraction = 0.5`)

---

## 5. Relational Database Schema (MySQL)

Defined in [`database/create.sql`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/database/create.sql) and seeded via [`database/insert.sql`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/database/insert.sql), accessed through [`consults/consult_database.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/consults/consult_database.py):

```mermaid
erDiagram
  crops ||--o{ costs : "has reference costs"
  crops ||--o{ weather_limits : "constrained by"
  weather ||--o{ weather_limits : "defines bounds"
  crops ||--o{ nutrient_consumption : "consumes"
  nutrients ||--o{ nutrient_consumption : "measured in"
  fertilizers ||--o{ fertilizer_composition : "contains"
  nutrients ||--o{ fertilizer_composition : "nutrient ratio"

  crops {
    int id PK
    varchar name
    varchar description
    int months_to_grow
  }
  costs {
    int id PK
    int crop_id FK
    varchar units
    decimal surface
    decimal price_per_unit
    decimal units_produced
    decimal units_required
    varchar source
    int year
  }
  weather {
    int id PK
    varchar name
    varchar unit
  }
  weather_limits {
    int id PK
    int crop_id FK
    int weather_id FK
    decimal limit_min
    decimal limit_max
  }
  nutrients {
    int id PK
    varchar name
    varchar unit
  }
  nutrient_consumption {
    int id PK
    int crop_id FK
    int nutrient_id FK
    decimal min_amount
    decimal max_amount
  }
  fertilizers {
    int id PK
    varchar name
    decimal value_in_market
    varchar units
  }
  fertilizer_composition {
    int id PK
    int fertilizer_id FK
    int nutrient_id FK
    decimal percentage_of_nutrient
  }
```

> **Offline Fallback Support:** `CropRecommendationEnv` is designed to gracefully fall back to built-in literature defaults if the MySQL server is unreachable, allowing unit tests and standalone evaluations to run without an active database connection.

---

## 6. Installation & Setup

### Prerequisites
- **Python:** 3.10+
- **MySQL Server:** 8.0+ (running on `127.0.0.1:3306` or configured in [`config/config.yaml`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/config/config.yaml))

### Step 1: Install Python Environment
On Windows, run the automated batch installer:
```cmd
install.bat
```
Or manually create a virtual environment and install [`requirements.txt`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/requirements.txt):
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Step 2: Initialize the MySQL Database
1. Update database credentials in [`config/config.yaml`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/config/config.yaml) if needed:
   ```yaml
   database:
     type: 'mysql'
     host: '127.0.0.1'
     port: 3306
     database: 'agricultural_reinforcement_learning'
     user: 'root'
     password: 'your_password'
   ```
2. Execute the schema creation and seed scripts:
   ```bash
   mysql -u root -p < database/create.sql
   mysql -u root -p agricultural_reinforcement_learning < database/insert.sql
   ```

---

## 7. Usage Guide

### Interactive CLI (`train_rl_agent.py`)
Run [`start.bat`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/start.bat) or launch the main script directly:
```bash
python train_rl_agent.py
```
You will be presented with an interactive menu:
```text
Select an option:
1. Train Model
2. Test Model
3. Generate Graphics
0. Exit
```
- **Option 1 (`Train Model`):** Loads `xgb_regressor.pkl` and `preprocessor.pkl`, initializes `CropRecommendationEnv` and `ActionMaskedDQN`, trains for `50,000` timesteps with `TerminationLoggerCallback`, exports metrics to `logs/training_metrics.csv`, and saves the trained agent to `models/check_points/dqn_crop_model.pkl`.
- **Option 2 (`Test Model`):** Loads the saved checkpoint `models/check_points/dqn_crop_model.pkl`, samples a test environment state, computes `action_masks()`, and outputs the feasible crops alongside the agent's deterministic recommendation.
- **Option 3 (`Generate Graphics`):** Runs the full visual audit suite in [`src/audit_graphics/audit_graphics.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/audit_graphics/audit_graphics.py), saving high-resolution (300 DPI) diagnostic plots to `notebooks/images/`.

### Running Unit Tests
Execute the environment self-check suite in [`tests/test_env.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/tests/test_env.py):
```bash
python tests/test_env.py
```

### Launching TensorBoard
Monitor training curves in real time:
```bash
tensorboard --logdir logs/dqn_tensorboard/
```

---

## 8. Evaluation, Telemetry & Visual Audits

The logging and visual audit pipeline ([`src/logger/logger.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/logger/logger.py) and [`src/audit_graphics/audit_graphics.py`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/audit_graphics/audit_graphics.py)) produces four core diagnostic artifacts in `notebooks/images/`:

1. **`dqn_training_curves.png` (`generate_training_curves`):**
   - 4-panel figure tracking **Episodic Return Trajectory** (`rollout/ep_rew_mean`), **Huber TD Loss** (`train/loss` on log scale), **Epsilon-Greedy Schedule** (`rollout/exploration_rate`), and **Episode Duration Stability** (`rollout/ep_len_mean`).
2. **`dqn_policy_evaluation.png` (`generate_benchmark_plot`):**
   - Evaluates 4 policies across multiple random seeds (`[42, 101, 2024]`):
     - **Unconstrained Random** (ignores action masks)
     - **Action-Masked Random** (uniformly samples feasible crops)
     - **DQN Agent (Ours)** (learned `ActionMaskedDQN` policy)
     - **Greedy Oracle** (exhaustively queries the yield and price models at each step to pick the highest immediate monthly reward)
   - Includes bar charts of mean cumulative return, boxplots of return variance/risk profile, and crop selection frequency shares.
3. **`dqn_climate_decision_map.png` (`generate_season_heatmap`):**
   - 2D pedoclimatic policy decision map sweeping **Mean Temperature ($10^\circ\text{C} - 36^\circ\text{C}$)** against **Annual Rainfall ($300\text{ mm} - 2600\text{ mm}$)**, visualizing the exact climate regimes where the agent switches crop recommendations.
4. **`dqn_rotation_and_soil_audit.png` (`generate_season_heatmap`):**
   - Multi-episode 36-month trajectory audit showing the sequence of planted crops, concurrent **soil $N, P, K$ depletion curves ($\text{kg/ha}$)**, and **cumulative net profit ($\text{USD/ha}$)** over time.

---

## 9. Data Sources & Academic References

### Datasets
- **Agronomic Yield & Soil Dataset:** Derived from Kaggle Smart Crop Recommendation & Crop Yield datasets ([`data/data_origin.txt`](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/data/data_origin.txt)).
- **Producer Commodity Prices & Agrochemical Costs:** Official statistics from Ecuador's *Sistema de Información Pública Agropecuaria (SIPA)* — *Ministerio de Agricultura y Ganadería (MAG)* (`2016–2026`).

### Foundational Literature
1. **Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998).** *Crop evapotranspiration: Guidelines for computing crop water requirements.* FAO Irrigation and Drainage Paper No. 56, Food and Agriculture Organization of the United Nations, Rome.
2. **Steduto, P., Hsiao, T. C., Fereres, E., & Raes, D. (2012).** *Crop yield response to water.* FAO Irrigation and Drainage Paper No. 66, Rome.
3. **Doorenbos, J., & Kassam, A. H. (1979).** *Yield response to water.* FAO Irrigation and Drainage Paper No. 33, Rome.
4. **FAO (2000).** *ECOCROP 1 & 2: The crop environmental requirements database and the crop compendium.* Land and Water Digital Media Series No. 9, Rome.
5. **Jones, J. W., Hoogenboom, G., Porter, C. H., Boote, K. J., et al. (2003).** *The DSSAT cropping system model.* European Journal of Agronomy, 18(3–4), 235–265.
