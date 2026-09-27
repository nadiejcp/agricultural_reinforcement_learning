import sys
import os
sys.path.insert(0, os.getcwd())
import joblib
import numpy as np
import torch
from stable_baselines3 import DQN
from src.envs.crop_env import CropRecommendationEnv
from src.simulator.yield_model import Model

# 1. Load DQN model and inspect architecture
model_path = "models/check_points/dqn_crop_model.pkl"
yield_model = Model("xgb_regressor.pkl", "preprocessor.pkl")
yield_model.load("models")
env = CropRecommendationEnv(model=yield_model)

agent = DQN.load(model_path, env=env)

print("=== DQN POLICY & Q-NETWORK ARCHITECTURE ===")
print("Policy:", agent.policy)
print("Q-Network:", agent.q_net)
print("Optimizer:", agent.policy.optimizer)
print("Loss function:", getattr(agent, "loss_fn", "Huber/SmoothL1/MSE"))
print("Gamma:", agent.gamma)
print("Batch size:", agent.batch_size)
print("Buffer size:", agent.buffer_size)
print("Learning rate:", agent.learning_rate)
print("Exploration initial/final/fraction:", agent.exploration_initial_eps, agent.exploration_final_eps, agent.exploration_fraction)
print("Target update interval:", agent.target_update_interval)

# 2. Multi-seed Evaluation of DQN agent
print("\n=== MULTI-SEED EVALUATION ===")
seeds = [42, 123, 456, 789, 2024]
n_eval_episodes = 500

results_per_seed = {}
for s in seeds:
    env.reset(seed=s)
    returns = []
    crop_counts = {c: 0 for c in env.crop_labels}
    for ep in range(n_eval_episodes):
        obs, _ = env.reset()
        action, _ = agent.predict(obs, deterministic=True)
        crop_counts[env.crop_labels[int(action)]] += 1
        _, reward, _, _, info = env.step(int(action))
        returns.append(reward)
    mean_ret = np.mean(returns)
    std_ret = np.std(returns)
    results_per_seed[s] = {
        "mean_return": mean_ret,
        "std_return": std_ret,
        "crop_counts": crop_counts
    }
    print(f"Seed {s}: Mean Reward = {mean_ret:.4f} +/- {std_ret:.4f}, Action Distribution = {crop_counts}")

overall_means = [v["mean_return"] for v in results_per_seed.values()]
print(f"\nOverall Multi-Seed Test Return: {np.mean(overall_means):.4f} +/- {np.std(overall_means):.4f}")

# 3. Baseline Comparison: Random Policy & Greedy Max Yield Oracle
print("\n=== BASELINE COMPARISON ===")
np.random.seed(42)
random_returns = []
oracle_returns = []

for ep in range(1000):
    obs, _ = env.reset()
    # Random
    rand_act = np.random.randint(0, len(env.crop_labels))
    # Oracle: evaluate all 6 crops and pick argmax profit
    best_profit = -1e9
    for a in range(len(env.crop_labels)):
        feat = obs.copy().reshape(1, -1)
        feat[0, 8:14] = 0.0
        feat[0, 8 + a] = 1.0
        y_pred = float(yield_model.predict(feat, is_preprocesed=True)[0])
        gross = y_pred * env.crop_market_prices[a]
        profit = (gross - env.crop_input_costs[a]) / 100.0
        if profit > best_profit:
            best_profit = profit
    oracle_returns.append(best_profit)
    
    # Random return
    feat = obs.copy().reshape(1, -1)
    feat[0, 8:14] = 0.0
    feat[0, 8 + rand_act] = 1.0
    y_pred = float(yield_model.predict(feat, is_preprocesed=True)[0])
    gross = y_pred * env.crop_market_prices[rand_act]
    profit = (gross - env.crop_input_costs[rand_act]) / 100.0
    random_returns.append(profit)

print(f"Random Baseline: Mean Return = {np.mean(random_returns):.4f} +/- {np.std(random_returns):.4f}")
print(f"Oracle (Argmax Profit): Mean Return = {np.mean(oracle_returns):.4f} +/- {np.std(oracle_returns):.4f}")
