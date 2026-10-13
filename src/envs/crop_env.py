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
    
    # 1. Load yield surrogate model
    if model is not None:
      self.yield_model = model
    else:
      raise ValueError("No model provided")

    # 2. Load crop labels
    self.crop_labels = self.load_labels(label_encoder_path)
    self.action_space = spaces.Discrete(len(self.crop_labels))
    
    # 3. Load prices and costs from database (with fallback)
    self.crop_market_prices, self.crop_input_costs = self.load_prices_and_costs(use_db=use_db)
    
    # 4. State space derived from X_train.pkl
    if x_train_path and os.path.exists(x_train_path):
      x_data = joblib.load(x_train_path)
      low = np.min(x_data, axis=0).astype(np.float32)
      high = np.max(x_data, axis=0).astype(np.float32)
    else:
      low = np.array([0.0, 0.0, 0.0, 3.5, 0.0, 0.0, -3], dtype=np.float32)
      high = np.array([300.0, 150.0, 300.0, 9.0, 100.0, 3000.0, 32.0], dtype=np.float32)
    self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
    
    self.current_state = None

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
    Retrieves prices and input costs from the database (insert.sql schema),
    falling back to crop_prices.json if the database is unavailable.
    """
    prices_map = {}
    costs_map = {}

    if use_db:
      try:
        records = db.get_crop_prices_and_costs()
        for row in records:
          name = str(row['name']).strip().lower()
          price_per_unit = float(row.get('price_per_unit', 0.0))
          units_req = float(row.get('units_required', 1.0) or 1.0)
          
          # Price per unit and calculated input cost per hectare
          prices_map[name] = price_per_unit
          costs_map[name] = price_per_unit * units_req
          print(f"Crop: {name}, Price: {price_per_unit}, Cost: {costs_map[name]}")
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
            break
          except Exception:
            pass

    # Build aligned numpy arrays for action indices
    market_prices = []
    input_costs = []
    default_prices = {'cotton': 296.0, 'maize': 18.26, 'potato': 38.0, 'rice': 36.0, 'sugarcane': 41.18, 'wheat': 23.0}
    default_costs = {'cotton': 148.0, 'maize': 18.26, 'potato': 760.0, 'rice': 108.0, 'sugarcane': 20.59, 'wheat': 69.0}

    for label in self.crop_labels:
      lbl_clean = str(label).strip().lower()
      market_prices.append(prices_map.get(lbl_clean, default_prices.get(lbl_clean, 200.0)))
      input_costs.append(costs_map.get(lbl_clean, default_costs.get(lbl_clean, 500.0)))

    return np.array(market_prices, dtype=np.float32), np.array(input_costs, dtype=np.float32)

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.current_state = self.observation_space.sample()
    return self.current_state, {}

  def step(self, action):
    # 1. Prepare features matching model training format (36 features)
    features = self.current_state.copy().reshape(1, -1)
    features[0, 8:14] = 0.0
    features[0, 8 + action] = 1.0
    
    # 2. Predict yield in ton/ha
    if self.yield_model is not None and hasattr(self.yield_model, 'predict'):
      predicted_yield_ton_ha = float(self.yield_model.predict(features, is_preprocesed=True)[0])
    else:
      predicted_yield_ton_ha = 5.0  # Default fallback yield
    predicted_yield_ton_ha = max(0.0, predicted_yield_ton_ha)
    
    # 3. Calculate reward ($/ha)
    gross_revenue = predicted_yield_ton_ha * self.crop_market_prices[action]
    net_profit = gross_revenue - self.crop_input_costs[action]
    
    # Scale reward to keep values stable
    reward = net_profit / 100.0
    
    terminated = True
    truncated = False
    
    info = {
        "crop": self.crop_labels[action],
        "predicted_yield_ton_ha": predicted_yield_ton_ha,
        "net_profit": net_profit
    }
    
    return self.current_state, reward, terminated, truncated, info