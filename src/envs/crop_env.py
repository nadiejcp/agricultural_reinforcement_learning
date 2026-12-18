# src/envs/crop_env.py
import os
import json
import joblib
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from consults.consult_database import db
from src.simulator.price_model import Price_Model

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
    8: "categorical__Crop_Type_Maize",
    9: "categorical__Crop_Type_Potato",
    10: "categorical__Crop_Type_Rice",
    11: "categorical__Crop_Type_Sugarcane",
    12: "categorical__Crop_Type_Wheat",
    13: "remainder__N",
    14: "remainder__P",
    15: "remainder__K",
    16: "remainder__Soil_pH",
    17: "remainder__Soil_Moisture",
    18: "remainder__Organic_Carbon",
    19: "remainder__Temperature",
    20: "remainder__Humidity",
    21: "remainder__Rainfall",
    22: "remainder__Sunlight_Hours",
    23: "remainder__Wind_Speed",
    24: "remainder__Altitude",
    25: "remainder__Fertilizer_Used",
    26: "remainder__Pesticide_Used",
    27: "passed_months",
    28: "target_months",
  }
  # Enable bidirectional lookup: variable name -> index (with and without prefix)
  OBS_IDX.update({v: k for k, v in list(OBS_IDX.items())})
  OBS_IDX.update({v.split("__")[-1]: k for k, v in list(OBS_IDX.items()) if isinstance(k, int) and "__" in v})
  obs_idx = OBS_IDX

  def __init__(self, model=None, label_encoder_path="models/label_encoder.pkl", x_train_path="data/X_train.pkl"):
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
    self.crop_units_req, self.crop_months_to_grow, self.min_cycle = self.load_prices_and_costs()

    self.nutrient_uptake_targets = self.load_nutrient_targets()
    
    # 4. State space derived from X_train.pkl (+ passed_months, target_months)
    self.target_months = 36
    if x_train_path and os.path.exists(x_train_path):
      x_data = joblib.load(x_train_path)
      low = np.min(x_data, axis=0).astype(np.float32)
      high = np.max(x_data, axis=0).astype(np.float32)
    else:
      num_features = self.obs_idx["passed_months"]
      low = np.zeros(num_features, dtype=np.float32)
      low[self.obs_idx["N"]:self.obs_idx["K"] + 1] = [30.0, 15.0, 20.0]  # Min N, P, K
      low[self.obs_idx["Soil_pH"]] = 4.8                   # Min pH
      high = np.ones(num_features, dtype=np.float32)
      high[self.obs_idx["N"]:self.obs_idx["K"] + 1] = [179.0, 99.0, 149.0] # Max N, P, K
      high[self.obs_idx["Soil_pH"]] = 8.2                     # Max pH
      high[self.obs_idx["Rainfall"]] = 3000.0                  # Max rainfall
    
    # 5. Crop nutrient uptake specifications (kg/ha over full growth cycle)
    self.nutrient_depletion_table = self.nutrient_uptake_targets
    self.fertilizer_prices = db.get_fertilizer_prices()
    self.weather_limits = self.load_weather_limits_from_db()

    for c_limits in self.weather_limits.values():
      for code, (vmin, vmax) in c_limits.items():
        if code in self.obs_idx:
          idx = self.obs_idx[code]
          low[idx] = min(low[idx], np.float32(vmin))
          high[idx] = max(high[idx], np.float32(vmax))
    self.n_yield_features = len(low)
    low = np.concatenate([low, np.array([0.0, 0.0], dtype=np.float32)])
    high = np.concatenate([high, np.array([float(self.target_months), float(self.target_months)], dtype=np.float32)])
    self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    self.current_state = None
    self.current_month = 1
    self.passed_months = 0
    self.episode_crop_history = []
    self.price_model = Price_Model()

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
    return ['Maize', 'Potato', 'Rice', 'Sugarcane', 'Wheat']

  def load_nutrient_targets(self):
    """
    Retrieves nutrient uptake targets (kg/ha) from database, falling back to literature midpoints.
    """
    targets = {}
    try:
      nutrient_map = {1: 'N', 2: 'P', 3: 'K'}
      records = db.get_crop_nutrient_consumption()
      for row in records:
        c_name = str(row['crop_name']).strip().lower()
        n_id = row['nutrient_id']
        n_key = nutrient_map.get(n_id, str(row['nutrient_name'])[:1].upper())
        min_amt = float(row['min_amount'] or 0.0)
        max_amt = float(row['max_amount'] or 0.0)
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
      state_idx = self.obs_idx['N']
      default_eff_soil = 0.30
      default_fue = 0.50
      default_org_min = 10.0 * float(self.current_state[self.obs_idx['Organic_Carbon']]) if self.current_state is not None else 10.0
    elif ft in ('P', 'PHOSPHORUS', 'PHOSPHATE', 'P2O5'):
      nutrient_key = 'P'
      state_idx = self.obs_idx['P']
      default_eff_soil = 0.20
      default_fue = 0.20
      default_org_min = 0.0
    elif ft in ('K', 'POTASSIUM', 'POTASH', 'K2O'):
      nutrient_key = 'K'
      state_idx = self.obs_idx['K']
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

  def load_prices_and_costs(self):
    """
    Retrieves prices, input costs, and growth duration from the database,
    falling back to local configuration / defaults if the database is unavailable.
    """
    units_req = {}
    months_map = {}
    min_cycle = 99
    try:
      records = db.get_crop_prices_and_costs()
      for row in records:
        name = str(row['name']).strip().lower()
        months_to_grow = int(row.get('months_to_grow', 0) or 0)
        months_map[name] = months_to_grow
        units_req[name] = float(row.get('units_required', 1.0) or 1.0)
        if months_to_grow < min_cycle:
          min_cycle = months_to_grow
    except Exception as e:
      print(f"Notice: Database query for prices/costs skipped ({e}). Falling back to local configuration.")

    return units_req, months_map, min_cycle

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

    n_idx, p_idx, k_idx = self.obs_idx['N'], self.obs_idx['P'], self.obs_idx['K']
    self.current_state[n_idx] = np.clip(self.current_state[n_idx] - monthly_n, self.observation_space.low[n_idx], self.observation_space.high[n_idx])
    self.current_state[p_idx] = np.clip(self.current_state[p_idx] - monthly_p, self.observation_space.low[p_idx], self.observation_space.high[p_idx])
    self.current_state[k_idx] = np.clip(self.current_state[k_idx] - monthly_k, self.observation_space.low[k_idx], self.observation_space.high[k_idx])

    # 1-indexed modular advance for total_months:
    self.current_month = ((self.current_month - 1 + total_months) % 12) + 1

    return self.current_state

  def get_costs(self, active_crop: int, total_months: int):
    crop_name = self.crop_labels[active_crop].strip().lower()
    uptake = self.nutrient_depletion_table.get(crop_name)
    required_values = {
      'P': [0, 0], #first is total weight in kg, second is value in dollars per kg
      'K': [0, 0],
      'N': [0, 0]
    }
    for pf in self.fertilizer_prices:
      if 'DAP' in pf['fertilizer'] and pf['nutrient'] == 'Phosphorus':
        required_values['P'] = [100 * uptake['P'] / float(pf['p']), float(pf['value_in_market'])]
      if 'Urea' in pf['fertilizer'] and pf['nutrient'] == 'Nitrogen':
        required_values['N'] = [100 * uptake['N'] / float(pf['p']), float(pf['value_in_market'])]
      if 'MOP' in pf['fertilizer'] and pf['nutrient'] == 'Potassium':
        required_values['K'] = [100 * uptake['K'] / float(pf['p']), float(pf['value_in_market'])]
    
    for pf in self.fertilizer_prices:
      if 'DAP' in pf['fertilizer'] and pf['nutrient'] == 'Nitrogen':
        required_values['N'][0] -= required_values['P'][0] * float(pf['p']) / 100

    costs = 0

    for key in required_values:
      costs += required_values[key][0] * required_values[key][1]

    return costs, uptake

  def load_weather_limits_from_db(self):
    limits = {}
    obj = {
      'Temperature': 'remainder__Temperature',
      'Rainfall': 'remainder__Rainfall',
      'Humidity': 'remainder__Humidity',
      'Soil pH': 'remainder__Soil_pH',
      'Soil Moisture': 'remainder__Soil_Moisture'
    }
    default_limits = {
      'maize': {'remainder__Temperature': (20.0, 30.0), 'remainder__Humidity': (50.0, 75.0), 'remainder__Rainfall': (500.0, 800.0), 'remainder__Soil_pH': (5.8, 7.0), 'remainder__Soil_Moisture': (65.0, 85.0)},
      'potato': {'remainder__Temperature': (15.0, 20.0), 'remainder__Humidity': (60.0, 85.0), 'remainder__Rainfall': (400.0, 700.0), 'remainder__Soil_pH': (5.0, 6.5), 'remainder__Soil_Moisture': (70.0, 85.0)},
      'rice': {'remainder__Temperature': (25.0, 33.0), 'remainder__Humidity': (70.0, 85.0), 'remainder__Rainfall': (900.0, 2000.0), 'remainder__Soil_pH': (5.5, 7.0), 'remainder__Soil_Moisture': (95.0, 100.0)},
      'sugarcane': {'remainder__Temperature': (24.0, 30.0), 'remainder__Humidity': (60.0, 85.0), 'remainder__Rainfall': (1500.0, 2500.0), 'remainder__Soil_pH': (6.0, 7.5), 'remainder__Soil_Moisture': (70.0, 85.0)},
      'wheat': {'remainder__Temperature': (15.0, 22.0), 'remainder__Humidity': (50.0, 70.0), 'remainder__Rainfall': (450.0, 650.0), 'remainder__Soil_pH': (6.0, 7.5), 'remainder__Soil_Moisture': (60.0, 80.0)},
    }
    for crop in self.crop_labels:
      c_clean = crop.strip().lower()
      limits[c_clean] = {}
      try:
        recs = db.get_crop_weather_limits(c_clean)
        for r in recs:
          if r['name'] in obj:
            limits[c_clean][obj[r['name']]] = (float(r['v_min']), float(r['v_max']))
      except Exception:
        pass
      if not limits[c_clean] and c_clean in default_limits:
        limits[c_clean] = default_limits[c_clean]
    return limits

  def check_weather_limits(self, active_crop: int):
    try:
      crop_name = self.crop_labels[active_crop].strip().lower()
      crop_bounds = self.weather_limits.get(crop_name, {})
      print(f"Checking weather limits for crop '{crop_name}': {crop_bounds}")
      for code, (vmin, vmax) in crop_bounds.items():
        idx = self.obs_idx[code]
        if self.current_state[idx] < vmin or self.current_state[idx] > vmax:
          return False
    except Exception:
      return True

    return True

  def action_masks(self) -> np.ndarray:
    """
    Returns a boolean mask of shape (num_crops,) where True means the crop:
    1. Fits within the remaining time budget (passed_months + cycle <= target_months).
    2. Meets current climate/weather constraints.
    """
    mask = np.zeros(len(self.crop_labels), dtype=bool)
    prep_months = 1

    for crop_idx in range(len(self.crop_labels)):
      crop_name = self.crop_labels[crop_idx].strip().lower()
      total_cycle = int(self.crop_months_to_grow.get(crop_name, self.min_cycle)) + prep_months
      fits_time = (self.passed_months + total_cycle) <= self.target_months
      viable_weather = self.check_weather_limits(crop_idx)
      mask[crop_idx] = fits_time and viable_weather

    return mask

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.current_state = self.observation_space.sample().astype(np.float32)

    # Sample weather variables within database limits for a chosen target crop, keeping other features as sampled
    ref_crop = self.crop_labels[int(self.np_random.integers(0, len(self.crop_labels)))].strip().lower()
    crop_bounds = self.weather_limits.get(ref_crop, {})
    for code, (vmin, vmax) in crop_bounds.items():
      self.current_state[self.obs_idx[code]] = float(self.np_random.uniform(vmin, vmax))

    self.current_state[8:13] = 0.0
    self.current_month = int(self.np_random.integers(1, 13))
    if options and "start_month" in options:
      self.current_month = int(options["start_month"])
    self.episode_crop_history = []
    self.passed_months = 0
    self.target_months = 36
    self.current_state[self.obs_idx["passed_months"]] = float(self.passed_months)
    self.current_state[self.obs_idx["target_months"]] = float(self.target_months)

    return self.current_state.copy(), {"current_month": self.current_month}

  def step(self, action):
    active_crop = int(action)
    selected_crop = self.crop_labels[active_crop].lower()
    prep_months = 1  # Land preparation period
    total_cycle_months = int(self.crop_months_to_grow[selected_crop]) + prep_months

    self.episode_crop_history.append({
      "crop": self.crop_labels[active_crop],
      "duration": total_cycle_months
    })

    if (self.passed_months + total_cycle_months) > self.target_months:
      terminated = True
      truncated = False
      info = {
        "crop": self.crop_labels[active_crop],
        "failure": "not_enough_months",
        "crop_history": self.episode_crop_history,
        "passed_months": self.passed_months,
        "total_cycle_months": total_cycle_months,
        "target_months": self.target_months,
      }
      return self.current_state.copy(), -1.0, terminated, truncated, info

    if not self.check_weather_limits(active_crop):
      self.current_month = ((self.current_month + prep_months) % 12) + 1
      self.passed_months += prep_months + 1
      self.current_state[self.obs_idx["passed_months"]] = float(self.passed_months)
      remaining_months = self.target_months - self.passed_months
      can_grow_any = bool(np.any(self.action_masks()))
      terminated = self.passed_months >= self.target_months or not can_grow_any
      fail_info = {
        "crop": self.crop_labels[active_crop],
        "failure": "weather_limit_exceeded",
        "crop_history": self.episode_crop_history,
        "passed_months": self.passed_months,
      }
      return self.current_state.copy(), -1.0, terminated, False, fail_info
    
    features = self.current_state[:self.n_yield_features].copy().reshape(1, -1)
    features[0, 8:13] = 0.0
    crop_col = f"categorical__Crop_Type_{self.crop_labels[active_crop]}"
    if crop_col in self.obs_idx:
      features[0, self.obs_idx[crop_col]] = 1.0
    else:
      features[0, 8 + active_crop] = 1.0
      
    predicted_yield_ton_ha = max(0.0, float(self.yield_model.predict(features, is_preprocesed=True)[0]))
      
    gross_revenue = predicted_yield_ton_ha * 1000 * self.price_model.predict(selected_crop, self.passed_months + total_cycle_months) #self.crop_market_prices[active_crop]
    costs, fertilizer_uptake = self.get_costs(active_crop, total_cycle_months)
    net_profit = gross_revenue - costs
    reward = float(net_profit / total_cycle_months / 100.0)  # Scale for network stability

    self.update_state(active_crop, total_cycle_months)
    self.passed_months += total_cycle_months
    self.current_state[self.obs_idx["passed_months"]] = float(self.passed_months)

    info = {
      "crop": self.crop_labels[active_crop],
      "predicted_yield_ton_ha": predicted_yield_ton_ha,
      "net_profit": net_profit,
      "crop_history": self.episode_crop_history,
      "passed_months": self.passed_months,
      "total_cycle_months": total_cycle_months,
      "fertilizer_uptake": fertilizer_uptake
    }

    truncated = False
    remaining_months = self.target_months - self.passed_months
    can_grow_any = bool(np.any(self.action_masks()))
    terminated = self.passed_months >= self.target_months or not can_grow_any

    return self.current_state.copy(), reward, terminated, truncated, info
