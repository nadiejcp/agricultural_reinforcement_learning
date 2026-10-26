# scripts/train_rl_agent.py
import numpy as np
from src.envs.crop_env import CropRecommendationEnv
from src.agents.dqn_agents import create_dqn_agent
from src.simulator.yield_model import Model

from src.logger.logger import TerminationLoggerCallback
from src.audit_graphics.audit_graphics import generate_training_curves, generate_benchmark_plot, generate_season_heatmap

def train():
  model = Model("xgb_regressor.pkl", "preprocessor.pkl")
  model.load("models")

  print("Loading Crop Recommendation Environment...")
  env = CropRecommendationEnv(model=model)

  agent = create_dqn_agent(env)

  term_logger = TerminationLoggerCallback(check_freq=5_000, csv_path="logs/training_metrics.csv")

  total_timesteps = 50_000
  print(f"Training DQN Agent for {total_timesteps} steps...")
  agent.learn(total_timesteps=total_timesteps, callback=term_logger)

  save_path = "models/check_points/dqn_crop_model.pkl"
  agent.save(save_path)
  print(f"Model successfully saved to {save_path}")

def test():
  print("Loading Yield Model...")
  model = Model("xgb_regressor.pkl", "preprocessor.pkl")
  model.load("models")
  print("Loading Crop Recommendation Environment...")
  env = CropRecommendationEnv(model=model)
  print("Creating DQN Agent...")
  agent = create_dqn_agent(env)
  
  agent = agent.load(
    "models/check_points/dqn_crop_model.pkl",
    env=env,
    custom_objects={"observation_space": env.observation_space}
  )
  
  print("Resetting Environment...")
  test_obs, _ = env.reset()

  print("Retrieving proper crops via action_masks...")
  action_mask = env.action_masks()
  proper_crops = [env.crop_labels[i] for i, valid in enumerate(action_mask) if valid]
  print(f"Proper Crops for Environment: {proper_crops if proper_crops else 'None viable (falling back to all crops)'}")

  print("Predicting Action...")
  action, _states = agent.predict(test_obs, deterministic=True, action_masks=[action_mask])
  
  print("\n--- Test Recommendation ---")
  print(f"Soil & Climate Context: {np.round(test_obs, 2)}")
  print(f"Recommended Crop: {env.crop_labels[int(action)]} (Action ID: {action})")

def generate_graphics():
  generate_training_curves()
  generate_benchmark_plot()
  generate_season_heatmap()

if __name__ == "__main__":
  print('Select an option:')
  print('1. Train Model')
  print('2. Test Model')
  print('3. Generate Graphics')
  print('0. Exit')
  option = input('Enter option: ').strip()
  options = set([str(o) for o in range(1, 4)])
  while option in options:
    if option == '1':
      train()
    elif option == '2':
      test()
    elif option == '3':
      generate_graphics()
    option = input('Enter option: ').strip()

