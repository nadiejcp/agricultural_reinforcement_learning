import os
import sys
import types
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class _StubDB:
  def get_crop_prices_and_costs(self):
    return [
      {"name": "Maize", "months_to_grow": 4, "units_required": 1.0},
      {"name": "Potato", "months_to_grow": 3, "units_required": 20.0},
      {"name": "Rice", "months_to_grow": 5, "units_required": 3.0},
      {"name": "Sugarcane", "months_to_grow": 12, "units_required": 0.5},
      {"name": "Wheat", "months_to_grow": 4, "units_required": 3.0},
    ]

  def get_crop_nutrient_consumption(self):
    rows = []
    specs = {
      "Maize": (150, 220, 60, 90, 140, 200),
      "Potato": (140, 200, 50, 75, 200, 320),
      "Rice": (100, 160, 35, 60, 120, 180),
      "Sugarcane": (180, 300, 60, 120, 250, 450),
      "Wheat": (100, 150, 40, 60, 80, 140),
    }
    for name, (n1, n2, p1, p2, k1, k2) in specs.items():
      rows.append({"crop_name": name, "nutrient_id": 1, "nutrient_name": "Nitrogen", "min_amount": n1, "max_amount": n2})
      rows.append({"crop_name": name, "nutrient_id": 2, "nutrient_name": "Phosphorus", "min_amount": p1, "max_amount": p2})
      rows.append({"crop_name": name, "nutrient_id": 3, "nutrient_name": "Potassium", "min_amount": k1, "max_amount": k2})
    return rows

  def get_fertilizer_prices(self):
    return [
      {"fertilizer": "Urea", "nutrient": "Nitrogen", "p": 46, "value_in_market": 0.5435},
      {"fertilizer": "Fosfato Diamónico - DAP", "nutrient": "Nitrogen", "p": 18, "value_in_market": 0.7287},
      {"fertilizer": "Fosfato Diamónico - DAP", "nutrient": "Phosphorus", "p": 46, "value_in_market": 0.7287},
      {"fertilizer": "Muriato de Potasio - MOP", "nutrient": "Potassium", "p": 60, "value_in_market": 0.3865},
    ]

  def get_crop_weather_limits(self, crop_name):
    return []


class _StubPriceModel:
  def __init__(self, total_months=36):
    pass

  def predict(self, crop_name, future_steps):
    return 0.5


def test_crop_env():
  # Stub database and price model so the self-check runs offline without MySQL
  stub_db_mod = types.ModuleType("consults.consult_database")
  stub_db_mod.db = _StubDB()
  sys.modules["consults.consult_database"] = stub_db_mod

  stub_price_mod = types.ModuleType("src.simulator.price_model")
  stub_price_mod.Price_Model = _StubPriceModel
  sys.modules["src.simulator.price_model"] = stub_price_mod

  from src.envs.crop_env import CropRecommendationEnv
  from src.simulator.yield_model import Model
  from src.agents.dqn_agents import create_dqn_agent

  yield_model = Model("xgb_regressor.pkl", "preprocessor.pkl")
  yield_model.load("models")
  env = CropRecommendationEnv(model=yield_model)

  assert env.observation_space.shape == (29,), f"Expected (29,), got {env.observation_space.shape}"
  assert env.n_yield_features == 27
  assert env.obs_idx["passed_months"] == 27
  assert env.obs_idx["target_months"] == 28

  obs, reset_info = env.reset(seed=42)
  assert obs.shape == (29,), f"Observation shape mismatch: {obs.shape}"
  assert env.observation_space.contains(obs), "Reset observation outside observation_space"
  assert obs[env.obs_idx["passed_months"]] == 0.0
  assert obs[env.obs_idx["target_months"]] == float(env.target_months) == 36.0
  assert "current_month" in reset_info

  # Valid crop step advances passed_months in the observation and slices yield features to 27
  mask = env.action_masks()
  valid_action = int(np.where(mask)[0][0])
  next_obs, reward, terminated, truncated, step_info = env.step(valid_action)
  assert next_obs.shape == (29,)
  assert env.observation_space.contains(next_obs), "Step observation outside observation_space"
  assert next_obs[env.obs_idx["passed_months"]] == float(step_info["passed_months"]) > 0.0
  assert next_obs[env.obs_idx["target_months"]] == 36.0

  # Weather failure path also updates passed_months in observation
  invalid_actions = np.where(~env.action_masks())[0]
  if len(invalid_actions) > 0:
    prev_passed = env.passed_months
    fail_obs, fail_rew, _, _, fail_info = env.step(int(invalid_actions[0]))
    assert fail_info["failure"] == "weather_limit_exceeded"
    assert fail_obs[env.obs_idx["passed_months"]] == float(env.passed_months) == float(prev_passed + 2)
    assert fail_obs[env.obs_idx["target_months"]] == 36.0

  # Budget overflow path preserves passed_months and target_months
  env.passed_months = 34
  env.current_state[env.obs_idx["passed_months"]] = 34.0
  over_obs, over_rew, over_term, _, over_info = env.step(valid_action)
  assert over_term is True
  assert over_info["failure"] == "not_enough_months"
  assert over_obs[env.obs_idx["passed_months"]] == 34.0
  assert over_obs[env.obs_idx["target_months"]] == 36.0

  # Verify ActionMaskedDQN accepts the 29-dim observation end-to-end
  obs, _ = env.reset(seed=7)
  agent = create_dqn_agent(env, tensorboard_log_dir=None)
  act, _ = agent.predict(obs, deterministic=True, action_masks=[env.action_masks()])
  assert 0 <= int(act) < env.action_space.n

  print("CropRecommendationEnv self-check passed successfully.")


if __name__ == "__main__":
  test_crop_env()
