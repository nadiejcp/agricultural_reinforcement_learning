# scripts/train_rl_agent.py
import numpy as np
from src.envs.crop_env import CropRecommendationEnv
from src.agents.dqn_agent import create_dqn_agent

def main():
  # 1. Initialize custom environment
  print("Loading Crop Recommendation Environment...")
  env = CropRecommendationEnv(model_path="models/yield_surrogate.pkl")

  # 2. Build DQN Agent
  agent = create_dqn_agent(env)

  # 3. Train agent over 50,000 simulated seasons
  total_timesteps = 50_000
  print(f"Training DQN Agent for {total_timesteps} steps...")
  agent.learn(total_timesteps=total_timesteps)

  # 4. Save the trained checkpoint
  save_path = "models/check_points/dqn_crop_model"
  agent.save(save_path)
  print(f"Model successfully saved to {save_path}.zip")

  # 5. Evaluate on a sample soil context
  crop_names = {0: "Maize", 1: "Wheat", 2: "Rice", 3: "Soybeans", 4: "Potatoes"}
  
  test_obs, _ = env.reset()
  action, _states = agent.predict(test_obs, deterministic=True)
  
  print("\n--- Test Recommendation ---")
  print(f"Soil & Climate Context: {np.round(test_obs, 2)}")
  print(f"Recommended Crop: {crop_names[int(action)]} (Action ID: {action})")

if __name__ == "__main__":
  main()