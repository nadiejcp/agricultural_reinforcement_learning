import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.envs.crop_env import CropRecommendationEnv

def test_crop_env():
  env = CropRecommendationEnv(use_db=False)
  
  # Check labels loaded
  assert len(env.crop_labels) > 0, "Labels should not be empty"
  assert env.action_space.n == len(env.crop_labels), "Action space size must match crop label count"
  assert len(env.crop_market_prices) == len(env.crop_labels), "Prices array size must match crop count"
  assert len(env.crop_input_costs) == len(env.crop_labels), "Costs array size must match crop count"
  assert len(env.crop_months_to_grow) == len(env.crop_labels), "Months to grow size must match crop count"
  
  # Check environment reset
  obs, reset_info = env.reset()
  assert obs.shape == (36,), f"Observation shape mismatch: {obs.shape}"
  assert "current_month" in reset_info
  
  # Test monthly step cycle and nutrient depletion
  action = 1  # Maize (typically 4 months)
  target_months = int(env.crop_months_to_grow[action])
  initial_n, initial_p, initial_k = obs[22], obs[23], obs[24]
  
  prev_n, prev_p, prev_k = initial_n, initial_p, initial_k
  
  for step_idx in range(1, target_months + 1):
    obs, reward, terminated, truncated, step_info = env.step(action)
    
    # Assert nutrients decreased or clamped at minimum bound
    assert obs[22] <= prev_n
    assert obs[23] <= prev_p
    assert obs[24] <= prev_k
    prev_n, prev_p, prev_k = obs[22], obs[23], obs[24]
    
    if step_idx < target_months:
      assert not terminated, f"Expected terminated=False at step {step_idx}/{target_months}"
      assert reward == 0.0
      assert step_info["harvested"] is False
    else:
      assert terminated is True, f"Expected terminated=True at step {step_idx}/{target_months}"
      assert step_info["harvested"] is True
      assert "crop" in step_info
      assert "net_profit" in step_info
      assert "predicted_yield_ton_ha" in step_info

  # Test get_fertilizer_consumption calculation
  cotton_n_req = env.get_fertilizer_consumption(1, 'N', soil_efficiency=0.3, organic_mineralization=10.0, fue=0.5)
  expected_n_req = max(0.0, (env.nutrient_uptake_targets['cotton']['N'] - (obs[22] * 0.3) - 10.0) / 0.5)
  assert abs(cotton_n_req - expected_n_req) < 1e-4, f"Fertilizer N requirement mismatch: {cotton_n_req} vs {expected_n_req}"

  # Test P and K types
  p_req = env.get_fertilizer_consumption(2, 'P')
  k_req = env.get_fertilizer_consumption(3, 'K')
  assert p_req >= 0.0, "Fertilizer P requirement must be non-negative"
  assert k_req >= 0.0, "Fertilizer K requirement must be non-negative"

  print("CropRecommendationEnv self-check passed successfully.")

if __name__ == "__main__":
  test_crop_env()
