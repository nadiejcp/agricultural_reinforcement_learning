# src/envs/crop_env.py
import os
import json
import joblib
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from consults.consult_database import db

class CropRecommendationEnv(gym.Env):
  def __init__(self, model=None, label_encoder_path="models/label_encoder.pkl", x_train_path="data/X_train.pkl", use_db=True):
    super(CropRecommendationEnv, self).__init__()
    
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
    self.nutrient_depletion_table = {
      'cotton': {'N': 90.0, 'P': 30.0, 'K': 60.0},
      'maize': {'N': 100.0, 'P': 40.0, 'K': 80.0},
      'potato': {'N': 110.0, 'P': 45.0, 'K': 120.0},
      'rice': {'N': 80.0, 'P': 30.0, 'K': 75.0},
      'sugarcane': {'N': 130.0, 'P': 50.0, 'K': 120.0},
      'wheat': {'N': 80.0, 'P': 35.0, 'K': 60.0},
    }

    self.current_state = None
    self.current_month = 1
    self.active_crop = None
    self.growth_elapsed = 0
    self.target_months = 0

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

  def update_state(self, action: int):
    """
    Updates the environment state for the next month:
    - Reduces soil macronutrients (N, P, K at indices 22-24) based on crop uptake.
    - Advances current month (1-12 cycle).
    - Updates season one-hot flags (indices 14-16) to align with the active month.
    """
    crop_name = self.crop_labels[action].strip().lower()
    total_months = max(1, int(self.crop_months_to_grow[action]))
    uptake = self.nutrient_depletion_table.get(crop_name, {'N': 80.0, 'P': 30.0, 'K': 60.0})

    # Deplete nutrients per monthly step
    monthly_n = uptake['N'] / total_months
    monthly_p = uptake['P'] / total_months
    monthly_k = uptake['K'] / total_months

    self.current_state[22] = np.clip(self.current_state[22] - monthly_n, self.observation_space.low[22], self.observation_space.high[22])
    self.current_state[23] = np.clip(self.current_state[23] - monthly_p, self.observation_space.low[23], self.observation_space.high[23])
    self.current_state[24] = np.clip(self.current_state[24] - monthly_k, self.observation_space.low[24], self.observation_space.high[24])

    # Advance month (1 to 12)
    self.current_month = (self.current_month % 12) + 1

    # Update Season one-hot flags: Kharif (14), Rabi (15), Zaid (16)
    self.current_state[14:17] = 0.0
    if self.current_month in (7, 8, 9, 10):
      self.current_state[14] = 1.0  # Kharif (monsoon)
    elif self.current_month in (11, 12, 1, 2, 3):
      self.current_state[15] = 1.0  # Rabi (winter)
    else:
      self.current_state[16] = 1.0  # Zaid (summer transition)

    return self.current_state

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.current_state = self.observation_space.sample().astype(np.float32)

    # Determine start month
    if options and "start_month" in options:
      self.current_month = int(options["start_month"])
    elif self.current_state[14] == 1.0:
      self.current_month = 7   # Kharif
    elif self.current_state[15] == 1.0:
      self.current_month = 11  # Rabi
    elif self.current_state[16] == 1.0:
      self.current_month = 4   # Zaid
    else:
      self.current_month = 1

    self.active_crop = None
    self.growth_elapsed = 0
    self.target_months = 0
    return self.current_state, {"current_month": self.current_month}

  def step(self, action):
    # Initialize growth cycle upon planting
    if self.active_crop is None:
      self.active_crop = int(action)
      self.target_months = int(self.crop_months_to_grow[self.active_crop])
      self.growth_elapsed = 0

    self.growth_elapsed += 1
    self.update_state(self.active_crop)

    terminated = self.growth_elapsed >= self.target_months
    truncated = False

    if terminated:
      # Harvest at maturity
      features = self.current_state.copy().reshape(1, -1)
      features[0, 8:14] = 0.0
      features[0, 8 + self.active_crop] = 1.0

      if self.yield_model is not None and hasattr(self.yield_model, 'predict'):
        predicted_yield_ton_ha = float(self.yield_model.predict(features, is_preprocesed=True)[0])
      else:
        predicted_yield_ton_ha = 5.0
      predicted_yield_ton_ha = max(0.0, predicted_yield_ton_ha)

      gross_revenue = predicted_yield_ton_ha * self.crop_market_prices[self.active_crop]
      net_profit = gross_revenue - self.crop_input_costs[self.active_crop]
      reward = net_profit / 100.0

      info = {
        "crop": self.crop_labels[self.active_crop],
        "predicted_yield_ton_ha": predicted_yield_ton_ha,
        "net_profit": net_profit,
        "current_month": self.current_month,
        "months_grown": self.growth_elapsed,
        "harvested": True
      }

      # Reset active crop cycle on termination
      self.active_crop = None
      self.growth_elapsed = 0
    else:
      reward = 0.0
      info = {
        "crop": self.crop_labels[self.active_crop],
        "growth_progress": f"{self.growth_elapsed}/{self.target_months}",
        "current_month": self.current_month,
        "harvested": False
      }

    return self.current_state, reward, terminated, truncated, info