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
    
    # Check environment reset & step
    obs, info = env.reset()
    assert obs.shape == (7,), f"Observation shape mismatch: {obs.shape}"
    
    obs, reward, terminated, truncated, step_info = env.step(0)
    assert terminated is True
    assert "crop" in step_info
    assert "net_profit" in step_info
    assert "predicted_yield_ton_ha" in step_info
    print("CropRecommendationEnv self-check passed successfully.")

if __name__ == "__main__":
    test_crop_env()
