# src/envs/crop_env.py
import os
import json
import joblib
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from consults.consult_database import db

class CropRecommendationEnv(gym.Env):

  OBS_IDX = {
    0: "categorical__Soil_Type_Clay",
    1: "categorical__Soil_Type_Loamy",
    2: "categorical__Soil_Type_Sandy",
    3: "categorical__Soil_Type_Silt",
    4: "categorical__Irrigation_Type_Canal",
    5: "categorical__Irrigation_Type_Drip",
    6: "categorical__Irrigation_Type_Rainfed",
    7: "categorical__Irrigation_Type_Sprinkler",
    8: "categorical__Crop_Type_Cotton",
    9: "categorical__Crop_Type_Maize",
    10: "categorical__Crop_Type_Potato",
    11: "categorical__Crop_Type_Rice",
    12: "categorical__Crop_Type_Sugarcane",
    13: "categorical__Crop_Type_Wheat",
    14: "categorical__Season_Kharif",
    15: "categorical__Season_Rabi",
    16: "categorical__Season_Zaid",
    17: "categorical__Region_Central",
    18: "categorical__Region_East",
    19: "categorical__Region_North",
    20: "categorical__Region_South",
    21: "categorical__Region_West",
    22: "remainder__N",
    23: "remainder__P",
    24: "remainder__K",
    25: "remainder__Soil_pH",
    26: "remainder__Soil_Moisture",
    27: "remainder__Organic_Carbon",
    28: "remainder__Temperature",
    29: "remainder__Humidity",
    30: "remainder__Rainfall",
    31: "remainder__Sunlight_Hours",
    32: "remainder__Wind_Speed",
    33: "remainder__Altitude",
    34: "remainder__Fertilizer_Used",
    35: "remainder__Pesticide_Used",
  }
  # Enable bidirectional lookup: variable name -> index (with and without prefix)
  OBS_IDX.update({v: k for k, v in list(OBS_IDX.items())})
  OBS_IDX.update({v.split("__")[-1]: k for k, v in list(OBS_IDX.items()) if isinstance(k, int) and "__" in v})
  obs_idx = OBS_IDX

  def __init__(self, model=None, label_encoder_path="models/label_encoder.pkl", x_train_path="data/X_train.pkl", use_db=True):
    super(CropRecommendationEnv, self).__init__()
    self.obs_idx = self.OBS_IDX
    
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if label_encoder_path and not os.path.isabs(label_encoder_path):
      alt = os.path.join(root_dir, label_encoder_path)
      if os.path.exists(alt):
        label_encoder_path = alt
    if x_train_path and not os.path.isabs(x_train_path):
      alt = os.path.join(root_dir, x_train_path)
      if os.path.exists(alt):
        x_train_path = alt

    # 1. Yield surrogate model
    self.yield_model = model

    # 2. Load crop labels
    self.crop_labels = self.load_labels(label_encoder_path)
    self.action_space = spaces.Discrete(len(self.crop_labels))
    
    # 3. Load prices, costs, and months to grow from database (with fallback)
    self.crop_market_prices, self.crop_input_costs, self.crop_months_to_grow = self.load_prices_and_costs(use_db=use_db)
    self.nutrient_uptake_targets = self.load_nutrient_targets(use_db=use_db)
    
    # 4. State space derived from X_train.pkl
    if x_train_path and os.path.exists(x_train_path):
      x_data = joblib.load(x_train_path)
      low = np.min(x_data, axis=0).astype(np.float32)
      high = np.max(x_data, axis=0).astype(np.float32)
    else:
      low = np.zeros(36, dtype=np.float32)
      low[22:25] = [30.0, 15.0, 20.0]  # Min N, P, K
      low[25] = 4.8                   # Min pH
      high = np.ones(36, dtype=np.float32)
      high[22:25] = [179.0, 99.0, 149.0] # Max N, P, K
      high[25] = 8.2                     # Max pH
      high[30] = 3000.0                  # Max rainfall
    self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
    
    # 5. Crop nutrient uptake specifications (kg/ha over full growth cycle)
    self.nutrient_depletion_table = self.nutrient_uptake_targets

    self.current_state = None
    self.current_month = 1
    self.passed_months = 0
    self.target_months = 36

  def load_labels(self, label_encoder_path="models/label_encoder.pkl"):
    """
    Loads the crop labels from the label encoder file, or falls back to standard crop classes.
    """
    if label_encoder_path and os.path.exists(label_encoder_path):
      try:
        le = joblib.load(label_encoder_path)
        if hasattr(le, 'classes_'):
          return list(le.classes_)
        if isinstance(le, (list, tuple)):
          return list(le)
      except Exception as e:
        print(f"Warning: Could not load label encoder from {label_encoder_path}: {e}")

    # Fallback to default crop labels
    return ['Cotton', 'Maize', 'Potato', 'Rice', 'Sugarcane', 'Wheat']

  def load_nutrient_targets(self, use_db=True):
    """
    Retrieves nutrient uptake targets (kg/ha) from database, falling back to literature midpoints.
    """
    default_uptake = {
      'cotton': {'N': 150.0, 'P': 50.0, 'K': 140.0},
      'maize': {'N': 185.0, 'P': 75.0, 'K': 170.0},
      'potato': {'N': 170.0, 'P': 62.5, 'K': 260.0},
      'rice': {'N': 130.0, 'P': 47.5, 'K': 150.0},
      'sugarcane': {'N': 240.0, 'P': 90.0, 'K': 350.0},
      'wheat': {'N': 125.0, 'P': 50.0, 'K': 110.0},
    }
    targets = {}
    if use_db:
      try:
        nutrient_map = {1: 'N', 2: 'P', 3: 'K'}
        records = db.get_crop_nutrient_consumption()
        for row in records:
          c_name = str(row.get('crop_name', '')).strip().lower()
          n_id = row.get('nutrient_id')
          n_key = nutrient_map.get(n_id, str(row.get('nutrient_name', ''))[:1].upper())
          min_amt = float(row.get('min_amount', 0.0) or 0.0)
          max_amt = float(row.get('max_amount', 0.0) or 0.0)
          if c_name not in targets:
            targets[c_name] = {}
          targets[c_name][n_key] = (min_amt + max_amt) / 2.0
      except Exception as e:
        print(f"Notice: Database query for nutrient targets skipped ({e}). Falling back to local configuration.")
    return targets if targets else default_uptake

  def get_fertilizer_consumption(
    self,
    crop_id: int,
    fertilizer_type: str,
    soil_efficiency: float = None,
    organic_mineralization: float = None,
    fue: float = None
  ) -> float:
    """
    Retrieves the fertilizer consumption for a given crop and fertilizer type.
    Fertilizer Requirement
    Fertilizer Requirement = (Crop Uptake Target - (Soil Available Nutrients × Efficiency_soil) - Organic Mineralization) / Fertilizer Use Efficiency (FUE)
    """
    # Resolve crop name from 1-based crop_id or 0-based action index
    if 1 <= crop_id <= len(self.crop_labels):
      crop_name = self.crop_labels[crop_id - 1].strip().lower()
    elif 0 <= crop_id < len(self.crop_labels):
      crop_name = self.crop_labels[crop_id].strip().lower()
    else:
      crop_name = self.crop_labels[max(0, min(crop_id, len(self.crop_labels) - 1))].strip().lower()

    ft = str(fertilizer_type).strip().upper()
    if ft in ('N', 'NITROGEN'):
      nutrient_key = 'N'
      state_idx = 22
      default_eff_soil = 0.30
      default_fue = 0.50
      default_org_min = 10.0 * float(self.current_state[27]) if self.current_state is not None else 10.0
    elif ft in ('P', 'PHOSPHORUS', 'PHOSPHATE', 'P2O5'):
      nutrient_key = 'P'
      state_idx = 23
      default_eff_soil = 0.20
      default_fue = 0.20
      default_org_min = 0.0
    elif ft in ('K', 'POTASSIUM', 'POTASH', 'K2O'):
      nutrient_key = 'K'
      state_idx = 24
      default_eff_soil = 0.50
      default_fue = 0.50
      default_org_min = 0.0
    else:
      raise ValueError(f"Unknown fertilizer_type '{fertilizer_type}'. Expected 'N', 'P', or 'K'.")

    eff_soil = soil_efficiency if soil_efficiency is not None else default_eff_soil
    org_min = organic_mineralization if organic_mineralization is not None else default_org_min
    fue_val = max(1e-6, fue if fue is not None else default_fue)

    if self.current_state is not None:
      soil_available = float(self.current_state[state_idx])
    else:
      soil_available = float((self.observation_space.low[state_idx] + self.observation_space.high[state_idx]) / 2.0)

    uptake_target = self.nutrient_uptake_targets.get(crop_name, {}).get(nutrient_key, 0.0)

    # ponytail: clamped at 0.0 because negative fertilizer requirement is unphysical when soil reserves exceed demand
    fertilizer_req = (uptake_target - (soil_available * eff_soil) - org_min) / fue_val
    return float(max(0.0, fertilizer_req))

  def load_prices_and_costs(self, use_db=True):
    """
    Retrieves prices, input costs, and growth duration from the database,
    falling back to local configuration / defaults if the database is unavailable.
    """
    prices_map = {}
    costs_map = {}
    months_map = {}

    if use_db:
      try:
        records = db.get_crop_prices_and_costs()
        for row in records:
          name = str(row['name']).strip().lower()
          price_per_unit = float(row.get('price_per_unit', 0.0) or 0.0)
          units_req = float(row.get('units_required', 1.0) or 1.0)
          months = int(row.get('months_to_grow', 0) or 0)

          prices_map[name] = price_per_unit
          costs_map[name] = price_per_unit * units_req
          if months > 0:
            months_map[name] = months
      except Exception as e:
        print(f"Notice: Database query for prices/costs skipped ({e}). Falling back to local configuration.")

    # Fallback to config/crop_prices.json if database gave no records
    if not prices_map:
      config_paths = ["config/crop_prices.json", "../config/crop_prices.json"]
      for cp in config_paths:
        if os.path.exists(cp):
          try:
            with open(cp, "r") as f:
              data = json.load(f)
              for k, v in data.items():
                prices_map[k.lower()] = float(v.get("price", 0.0))
                costs_map[k.lower()] = float(v.get("cost", 0.0))
                if "months_to_grow" in v:
                  months_map[k.lower()] = int(v.get("months_to_grow"))
            break
          except Exception:
            pass

    # Build aligned numpy arrays for action indices
    market_prices = []
    input_costs = []
    months_to_grow = []
    default_prices = {'cotton': 296.0, 'maize': 18.26, 'potato': 38.0, 'rice': 36.0, 'sugarcane': 41.18, 'wheat': 23.0}
    default_costs = {'cotton': 148.0, 'maize': 18.26, 'potato': 760.0, 'rice': 108.0, 'sugarcane': 20.59, 'wheat': 69.0}
    default_months = {'cotton': 6, 'maize': 4, 'potato': 3, 'rice': 5, 'sugarcane': 12, 'wheat': 4}

    for label in self.crop_labels:
      lbl_clean = str(label).strip().lower()
      market_prices.append(prices_map.get(lbl_clean, default_prices.get(lbl_clean, 200.0)))
      input_costs.append(costs_map.get(lbl_clean, default_costs.get(lbl_clean, 500.0)))
      months_to_grow.append(months_map.get(lbl_clean, default_months.get(lbl_clean, 4)))

    return (
      np.array(market_prices, dtype=np.float32),
      np.array(input_costs, dtype=np.float32),
      np.array(months_to_grow, dtype=np.int32)
    )

  def update_state(self, action: int, total_months: int):
    """
    Updates the environment state for the next month:
    - Reduces soil macronutrients (N, P, K at indices 22-24) based on crop uptake.
    - Advances current month (1-12 cycle).
    - Updates season one-hot flags (indices 14-16) to align with the active month.
    """
    crop_name = self.crop_labels[action].strip().lower()
    uptake = self.nutrient_depletion_table.get(crop_name, {'N': 80.0, 'P': 30.0, 'K': 60.0})

    # Deplete nutrients per monthly step
    monthly_n = uptake['N'] * total_months
    monthly_p = uptake['P'] * total_months
    monthly_k = uptake['K'] * total_months

    self.current_state[22] = np.clip(self.current_state[22] - monthly_n, self.observation_space.low[22], self.observation_space.high[22])
    self.current_state[23] = np.clip(self.current_state[23] - monthly_p, self.observation_space.low[23], self.observation_space.high[23])
    self.current_state[24] = np.clip(self.current_state[24] - monthly_k, self.observation_space.low[24], self.observation_space.high[24])

    # 1-indexed modular advance for total_months:
    self.current_month = ((self.current_month - 1 + total_months) % 12) + 1

    # Update Season one-hot flags: Kharif (14), Rabi (15), Zaid (16)
    self.current_state[14:17] = 0.0
    if self.current_month in (7, 8, 9, 10):
      self.current_state[14] = 1.0  # Kharif (monsoon)
    elif self.current_month in (11, 12, 1, 2, 3):
      self.current_state[15] = 1.0  # Rabi (winter)
    else:
      self.current_state[16] = 1.0  # Zaid (summer transition)

    return self.current_state

  def get_costs(self, active_crop: int, total_months: int):
    crop_name = self.crop_labels[active_crop].strip().lower()
    uptake = self.nutrient_depletion_table.get(crop_name, {'N': 80.0, 'P': 30.0, 'K': 60.0})
    prices_fertilizer = {'N': 1.0, 'P': 2.0, 'K': 3.0}
    costs = uptake['N'] * prices_fertilizer['N'] + uptake['P'] * prices_fertilizer['P'] + uptake['K'] * prices_fertilizer['K']
    return costs, uptake

  def check_weather_limits(self, active_crop: int):
    crop_name = self.crop_labels[active_crop].strip().lower()
    limits = db.get_crop_weather_limits(crop_name)
    obj = {
      'Temperature': 'remainder__Temperature',
      'Rainfall': 'remainder__Rainfall',
      'Humidity': 'remainder__Humidity',
      'Soil pH': 'remainder__Soil_pH',
      'Soil Moisture': 'remainder__Soil_Moisture'
    }
    for limit in limits:
      code = obj[limit['name']]
      idx = self.obs_idx[code]
      if self.current_state[idx] < limit['v_min'] or self.current_state[idx] > limit['v_max']:
        return False
    
    return True

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.passed_months = 0
    self.current_state = self.observation_space.sample().astype(np.float32)

    self.current_state[8:14] = 0.0
    self.current_month = int(self.np_random.integers(1, 13))
    if options and "start_month" in options:
      self.current_month = int(options["start_month"])

    self.current_state[14:17] = 0.0
    if self.current_month in (7, 8, 9, 10):
      self.current_state[14] = 1.0
    elif self.current_month in (11, 12, 1, 2, 3):
      self.current_state[15] = 1.0
    else:
      self.current_state[16] = 1.0

    return self.current_state.copy(), {"current_month": self.current_month}

  def step(self, action):
    active_crop = int(action)
    prep_months = 1  # Land preparation period
    total_cycle_months = int(self.crop_months_to_grow[active_crop]) + prep_months

    if (self.passed_months + total_cycle_months) > self.target_months:
      terminated = True
      truncated = False
      info = {
        "crop": self.crop_labels[active_crop],
        "failure": "not_enough_months",
        "current_month": self.current_month,
        "passed_months": self.passed_months,
      }
      return self.current_state.copy(), -1.0, terminated, truncated, info

    if not self.check_weather_limits(active_crop):
      fail_info = {
        "crop": self.crop_labels[active_crop],
        "failure": "weather_limit_exceeded",
        "current_month": self.current_month,
        "passed_months": self.passed_months,
      }
      return self.current_state.copy(), -1.0, True, False, fail_info
    
    features = self.current_state.copy().reshape(1, -1)
    features[0, 8:14] = 0.0
    features[0, 8 + active_crop] = 1.0
    
    predicted_yield_ton_ha = max(0.0, float(self.yield_model.predict(features, is_preprocesed=True)[0]))
    gross_revenue = predicted_yield_ton_ha * self.crop_market_prices[active_crop]
    costs, fertilizer_uptake = self.get_costs(active_crop, total_cycle_months)
    net_profit = gross_revenue - costs
    reward = float(net_profit / total_cycle_months / 100.0)  # Scale for network stability

    self.update_state(active_crop, total_cycle_months)
    self.passed_months += total_cycle_months

    info = {
      "crop": self.crop_labels[active_crop],
      "predicted_yield_ton_ha": predicted_yield_ton_ha,
      "net_profit": net_profit,
      "current_month": self.current_month,
      "passed_months": self.passed_months,
      "total_cycle_months": total_cycle_months,
      "fertilizer_uptake": fertilizer_uptake
    }

    min_cycle = int(np.min(self.crop_months_to_grow)) + prep_months
    remaining_months = self.target_months - self.passed_months
    terminated = self.passed_months == self.target_months or remaining_months < min_cycle
    truncated = False

    return self.current_state.copy(), reward, terminated, truncated, info
