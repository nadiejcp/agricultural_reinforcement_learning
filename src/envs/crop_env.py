# src/envs/crop_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import joblib

class CropRecommendationEnv(gym.Env):
  def __init__(self, model: Model):
    super(CropRecommendationEnv, self).__init__()
    
    self.yield_model = model
    self.action_space = spaces.Discrete(self.yield_model.number_of_crops())
    
    # Market price per ton ($/ton) and base production cost ($/ha)
    self.crop_market_prices = np.array([220.0, 260.0, 310.0, 450.0, 180.0], dtype=np.float32)
    self.crop_input_costs   = np.array([600.0, 500.0, 750.0, 550.0, 900.0], dtype=np.float32)
    
    # State space: [N, P, K, pH, Moisture, Rainfall, Temp]
    low = np.array([0.0, 0.0, 0.0, 3.5, 0.0, 0.0, -10.0], dtype=np.float32)
    high = np.array([300.0, 150.0, 300.0, 9.0, 100.0, 3000.0, 50.0], dtype=np.float32)
    self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
    
    self.current_state = None

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.current_state = self.observation_space.sample()
    return self.current_state, {}

  def step(self, action):
    # 1. Prepare features matching how you trained your model
    features = np.append(self.current_state, action).reshape(1, -1)
    
    # 2. Predict yield in ton/ha
    predicted_yield_ton_ha = float(self.yield_model.predict(features)[0])
    # Ensure non-negative yield
    predicted_yield_ton_ha = max(0.0, predicted_yield_ton_ha)
    
    # 3. Calculate reward ($/ha)
    gross_revenue = predicted_yield_ton_ha * self.crop_market_prices[action]
    net_profit = gross_revenue - self.crop_input_costs[action]
    
    # Scale reward to keep values stable (e.g., divided by 100 or 1000)
    reward = net_profit / 100.0
    
    terminated = True
    truncated = False
    
    info = {
        "predicted_yield_ton_ha": predicted_yield_ton_ha,
        "net_profit": net_profit
    }
    
    return self.current_state, reward, terminated, truncated, info