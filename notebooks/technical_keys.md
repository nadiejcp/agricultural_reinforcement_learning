# Technical Key Factors: Agricultural Yield Modeling Pipeline

This document synthesizes the technical determinations, data pipeline, and modeling results across the data science lifecycle ([01-data_analysis.ipynb](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/01-data_analysis.ipynb), [02-data_preprocessing.ipynb](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/02-data_preprocessing.ipynb), and [03-modelling.ipynb](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/03-modelling.ipynb)). It is structured as an authoritative reference for downstream presentation creation and technical briefs.

---

## 1. Executive Summary

- **Objective**: Develop a predictive surrogate model to forecast crop yield (`Crop_Yield_ton_per_hectare`) based on soil chemistry, environmental conditions, and agricultural management practices.
- **Data Scale**: 10,000 observations, 0 missing values, covering 6 crop varieties across varied agro-ecological environments.
- **Winning Model**: **XGBoost Regressor** ($R^2 = 0.9981$, Test RMSE = $1.0652\text{ ton/ha}$, Test MAE = $0.8486\text{ ton/ha}$).
- **Core Agronomic Insight**: Yield scale is governed primarily by crop physiology/type baseline (Sugarcane and Potato account for >99% of XGBoost feature gain), while soil nutrition ($N, P, K, \text{pH}, \text{moisture}$) and weather ($rainfall, temperature$) fine-tune intra-crop variation.
- **Role in Project Ecosystem**: Serves as the environment reward / transition model in the agricultural reinforcement learning decision framework.

---

## 2. Phase 1: Exploratory Data Analysis (EDA)

*Reference: [01-data_analysis.ipynb](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/01-data_analysis.ipynb)*

### 2.1 Dataset Profile & Data Quality
- **Volume**: 10,000 records.
- **Completeness**: 100% complete; zero null or NaN values across all 19 raw attributes.
- **Feature Categories**:
  - **Soil Characteristics**: Nitrogen ($N$), Phosphorus ($P$), Potassium ($K$), Soil pH ($4.8 - 8.2$), Soil Moisture ($15\% - 65\%$), Organic Carbon, Soil Type (`Sandy`, `Loamy`, `Clay`, `Silt`).
  - **Climate & Weather**: Temperature, Humidity, Rainfall, Sunlight Hours, Wind Speed, Altitude.
  - **Geographic & Temporal**: Region (`Central`, `East`, `North`, `South`, `West`), Season (`Kharif`, `Rabi`, `Zaid`).
  - **Management Practices**: Crop Type (`Cotton`, `Maize`, `Potato`, `Rice`, `Sugarcane`, `Wheat`), Irrigation Type (`Canal`, `Drip`, `Rainfed`, `Sprinkler`), Fertilizer Used, Pesticide Used.
  - **Output Metric**: `Crop_Yield_ton_per_hectare`.

### 2.2 Key Observations & Architectural Determinations
- **Distributions**: Continuous environmental variables ($N, P, K, \text{pH}, \text{Moisture}$, etc.) are well-dispersed and uniformly/normally distributed across physiological operating ranges, indicating synthetic or balanced benchmarking data.
- **EDA Variable Pruning Determination (Notebook 01 Resolution)**:
  - In initial exploratory notes, `Season` and `Region` were flagged as potentially redundant because climate variables (temperature, rainfall, altitude, humidity) directly capture localized seasonal physics.
  - `Crop_Yield_ton_per_hectare` was recognized as an ex-post harvest metric—separated from initial inputs and explicitly designated as the supervised regression target for the subsequent modeling phase.

---

## 3. Phase 2: Feature Engineering & Preprocessing Pipeline

*Reference: [02-data_preprocessing.ipynb](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/02-data_preprocessing.ipynb)*

### 3.1 Preprocessing Architecture
- **Target Specification**: $y = \text{Crop\_Yield\_ton\_per\_hectare}$ (continuous float).
- **Categorical Encoding**:
  - `ColumnTransformer` applying `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` to all 5 categorical features:
    - `Soil_Type` (4 categories: Clay, Loamy, Sandy, Silt)
    - `Irrigation_Type` (4 categories: Canal, Drip, Rainfed, Sprinkler)
    - `Crop_Type` (6 categories: Cotton, Maize, Potato, Rice, Sugarcane, Wheat)
    - `Season` (3 categories: Kharif, Rabi, Zaid)
    - `Region` (5 categories: Central, East, North, South, West)
  - Result: 22 binary dummy columns.
- **Numerical Pass-through**:
  - 14 continuous variables passed through unchanged (`remainder='passthrough'`) preserving physical interpretable units ($kg/ha$, $mm$, $^\circ C$, etc.).
- **Total Feature Dimensionality**: 36 transformed feature columns.

### 3.2 Train/Test Partitioning & Artifact Persistence
- **Split Ratio**: 80% Training ($8,000$ samples), 20% Holdout Testing ($2,000$ samples).
- **Split Seed**: `random_state=42`.
- **Exported Pipeline Artifacts**:
  - Preprocessed arrays: `X_train.pkl`, `X_test.pkl`, `y_train.pkl`, `y_test.pkl`.
  - Feature names lookup: `feature_names.pkl` (36 names).
  - Transformation pipeline: `preprocessor.pkl`.

---

## 4. Phase 3: Machine Learning Modeling & Benchmarking

*Reference: [03-modelling.ipynb](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/notebooks/03-modelling.ipynb)*

### 4.1 Candidate Architectures & Hyperparameters
1. **XGBoost Regressor (`XGBRegressor`)**:
   - `n_estimators`: 150
   - `learning_rate`: 0.08
   - `max_depth`: 6
   - `eval_metric`: `rmse`
   - Evaluation tracking: Real-time staged RMSE monitored simultaneously on train and test folds.
2. **Random Forest Regressor (`RandomForestRegressor`)**:
   - `n_estimators`: 150
   - `max_depth`: 12
   - `n_jobs`: -1
   - Evaluation tracking: Vectorized cumulative staged predictions across all 150 ensemble estimators.

### 4.2 Benchmark Results

| Model Architecture | Train $R^2$ | Test $R^2$ | Train RMSE (ton/ha) | Test RMSE (ton/ha) | Train MAE (ton/ha) | Test MAE (ton/ha) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Regressor** | **0.9991** | **0.9981** | **0.7085** | **1.0652** | **0.5552** | **0.8486** |
| **Random Forest Regressor** | 0.9993 | 0.9978 | 0.6212 | 1.1373 | 0.4966 | 0.9084 |

### 4.3 Convergence & Overfitting Analysis
- **XGBoost**: Demonstrated steady, asymptotic error reduction. Test RMSE closely tracked Train RMSE without divergent variance gap, highlighting excellent regularization at `learning_rate=0.08` and `max_depth=6`.
- **Random Forest**: Reached lower train error ($0.6212\text{ ton/ha}$), but higher test error ($1.1373\text{ ton/ha}$), indicating minor tree leaf overfitting compared to gradient boosted trees.
- **Winning Selection**: XGBoost was chosen and saved as production artifact `models/xgb_regressor.pkl` due to superior generalization error ($6.3\%$ lower test RMSE, $6.6\%$ lower test MAE).

---

## 5. Domain Analysis & Feature Importance Dynamics

### 5.1 Relative Feature Importance (XGBoost Split Gain)
1. **`Crop_Type_Sugarcane`**: $\approx 91.91\%$
2. **`Crop_Type_Potato`**: $\approx 7.89\%$
3. **`Crop_Type_Cotton`**: $\approx 0.09\%$
4. **`Crop_Type_Maize`**: $\approx 0.03\%$
5. **`Fertilizer_Used`**: $\approx 0.02\%$
6. **`Rainfall`**: $\approx 0.01\%$
7. **`Crop_Type_Wheat`**: $\approx 0.01\%$
8. **`Crop_Type_Rice`**: $\approx 0.01\%$
9. **`Soil_Moisture`**: $\approx 0.01\%$
10. **`Soil_pH`**: $< 0.01\%$

### 5.2 Agronomic Interpretation
- **Macro-scale yield tiering**: Different crop types exhibit vastly differing harvest biomass per hectare:
  - Sugarcane yields often reach $60 - 100+\text{ tons/ha}$.
  - Potato tuber yields range between $20 - 45\text{ tons/ha}$.
  - Cereals (Wheat, Rice, Maize) typically produce between $2 - 8\text{ tons/ha}$.
  - Because yield varies by orders of magnitude across crop categories, tree splits isolate crop type first.
- **Micro-scale yield optimization**: Once crop identity is anchored, soil nutrients ($N, P, K$), irrigation, fertilizer, and weather explain residual yield variation.

---

## 6. Slide-by-Slide Outline for Agent Presentation Generation

Agents tasked with building slides can map directly to this 6-slide structure:

- **Slide 1: Title & Project Context**
  - *Title*: Data-Driven Agricultural Modeling: From Raw Agronomics to Predictive Yield Models.
  - *Subtitle*: Feature engineering, model evaluation, and foundational components for Reinforcement Learning.
- **Slide 2: Exploratory Data Analysis & Clean Quality Base**
  - 10,000 agricultural observations, zero missing data, uniform feature coverage.
  - Physical variables covering soil chemistry, climate regimes, and management inputs.
- **Slide 3: Preprocessing Pipeline & Feature Transformation**
  - One-hot encoding of 5 categorical attributes ($22$ encoded features) + $14$ numerical features = $36$ total dimensions.
  - Clean reproducible split ($80/20$) with full pipeline serialization (`preprocessor.pkl`).
- **Slide 4: Model Comparison & Benchmark Metrics**
  - Head-to-head comparison table: XGBoost vs. Random Forest.
  - Test metrics spotlight: XGBoost achieving $R^2 = 0.9981$ and Test RMSE $1.0652\text{ ton/ha}$.
- **Slide 5: Feature Importance & Agronomic Insights**
  - Why `Crop_Type` dominates $>99\%$ of model splits (biological biomass variance between sugarcane/tubers vs. cereals).
  - The role of micro-environmental features ($N, P, K$, moisture, rainfall) in intra-crop optimization.
- **Slide 6: Conclusion & Path to Reinforcement Learning**
  - Deployment of `xgb_regressor.pkl` as a fast, high-fidelity environment simulation model.
  - Enabling RL agents to optimize dynamic irrigation, fertilization, and crop selection strategies under economic and ecological reward functions.
