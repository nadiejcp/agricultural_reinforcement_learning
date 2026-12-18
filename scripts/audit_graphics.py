# scripts/audit_graphics.py
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import glob
import numpy as np
import matplotlib.pyplot as plt
import tensorboard.backend.event_processing.event_accumulator as ea
from collections import Counter

from src.envs.crop_env import CropRecommendationEnv
from src.agents.dqn_agents import create_dqn_agent
from src.simulator.yield_model import Model

def get_latest_tensorboard_run(log_base="logs/dqn_tensorboard"):
  runs = sorted(glob.glob(os.path.join(log_base, "DQN_*")), key=os.path.getmtime, reverse=True)
  for r in runs[:10]:
    try:
      acc = ea.EventAccumulator(r)
      acc.Reload()
      tags = acc.Tags().get("scalars", [])
      if "rollout/ep_rew_mean" in tags:
        events = acc.Scalars("rollout/ep_rew_mean")
        if events and events[-1].step >= 20000:
          return r
    except Exception:
      continue
  return runs[0] if runs else os.path.join(log_base, "DQN_1")

def generate_training_curves(log_dir=None, output_path="notebooks/images/dqn_training_curves.png"):
  if log_dir is None:
    log_dir = get_latest_tensorboard_run()
  print(f"[1/4] Extracting TensorBoard metrics from {log_dir}...")
  acc = ea.EventAccumulator(log_dir)
  acc.Reload()

  scalars = {}
  for tag in ["rollout/ep_rew_mean", "train/loss", "rollout/exploration_rate", "rollout/ep_len_mean"]:
    if tag in acc.Tags().get("scalars", []):
      events = acc.Scalars(tag)
      scalars[tag] = {
        "steps": np.array([e.step for e in events]),
        "values": np.array([e.value for e in events])
      }

  plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
  fig, axes = plt.subplots(1, 4, figsize=(22, 5), dpi=300)

  # 1. Reward Curve
  if "rollout/ep_rew_mean" in scalars:
    s_rew = scalars["rollout/ep_rew_mean"]["steps"]
    v_rew = scalars["rollout/ep_rew_mean"]["values"]
    axes[0].plot(s_rew, v_rew, color="#1b7837", linewidth=2, label="DQN Rolling Mean Reward")
    if len(v_rew) > 20:
      smooth_rew = np.convolve(v_rew, np.ones(15)/15, mode="valid")
      axes[0].plot(s_rew[:len(smooth_rew)], smooth_rew, color="#00441b", linestyle="--", linewidth=2, label="Smoothed Trend")
    axes[0].set_title("Episodic Return Trajectory", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Environment Timesteps", fontsize=11)
    axes[0].set_ylabel("Scaled Reward (Net Profit / 100)", fontsize=11)
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.5)

  # 2. TD Loss
  if "train/loss" in scalars:
    s_loss = scalars["train/loss"]["steps"]
    v_loss = scalars["train/loss"]["values"]
    window = min(50, max(5, len(v_loss) // 20))
    smooth_loss = np.convolve(v_loss, np.ones(window)/window, mode="valid")
    axes[1].plot(s_loss, v_loss, color="#bdbdbd", alpha=0.35, label="Raw TD Loss")
    axes[1].plot(s_loss[:len(smooth_loss)], smooth_loss, color="#b2182b", linewidth=2, label=f"Smoothed Loss (W={window})")
    axes[1].set_yscale("log")
    axes[1].set_title("Huber TD Loss (Log Scale)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Environment Timesteps", fontsize=11)
    axes[1].set_ylabel("Loss (Huber)", fontsize=11)
    axes[1].legend(loc="upper right", frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.5)

  # 3. Exploration Rate
  if "rollout/exploration_rate" in scalars:
    s_eps = scalars["rollout/exploration_rate"]["steps"]
    v_eps = scalars["rollout/exploration_rate"]["values"]
    axes[2].plot(s_eps, v_eps, color="#2166ac", linewidth=2, label="Exploration Rate (ε)")
    axes[2].set_title("Epsilon-Greedy Schedule", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Environment Timesteps", fontsize=11)
    axes[2].set_ylabel("Epsilon (ε)", fontsize=11)
    axes[2].legend(loc="upper right", frameon=True)
    axes[2].grid(True, linestyle="--", alpha=0.5)

  # 4. Episode Length
  if "rollout/ep_len_mean" in scalars:
    s_len = scalars["rollout/ep_len_mean"]["steps"]
    v_len = scalars["rollout/ep_len_mean"]["values"]
    axes[3].plot(s_len, v_len, color="#7570b3", linewidth=2, label="Mean Episode Length")
    axes[3].set_title("Episode Duration Stability", fontsize=12, fontweight="bold")
    axes[3].set_xlabel("Environment Timesteps", fontsize=11)
    axes[3].set_ylabel("Steps per Episode", fontsize=11)
    axes[3].legend(loc="lower right", frameon=True)
    axes[3].grid(True, linestyle="--", alpha=0.5)

  plt.tight_layout()
  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  plt.savefig(output_path, bbox_inches="tight")
  plt.close()
  print(f"Saved: {output_path}")

def run_policy_benchmark(env, agent, n_episodes=150):
  """
  Evaluates 4 policies:
  1. Unconstrained Random
  2. Action-Masked Random
  3. Trained DQN Agent (Deterministic)
  4. Greedy Oracle (Chooses valid action with max instantaneous return)
  """
  print(f"[2/4] Running multi-policy statistical benchmark ({n_episodes} episodes)...")
  results = {
    "Unconstrained Random": [],
    "Action-Masked Random": [],
    "DQN Agent (Ours)": [],
    "Greedy Oracle": []
  }
  dqn_actions = []

  seeds = [42, 101, 2024]
  ep_per_seed = n_episodes // len(seeds)

  for seed in seeds:
    # 1. DQN Agent Evaluation
    for _ in range(ep_per_seed):
      obs, _ = env.reset(seed=seed)
      done = False
      ep_ret = 0.0
      while not done:
        mask = env.action_masks()
        action, _ = agent.predict(obs, deterministic=True, action_masks=[mask])
        dqn_actions.append(int(action))
        obs, rew, term, trunc, _ = env.step(action)
        ep_ret += rew
        done = term or trunc
      results["DQN Agent (Ours)"].append(ep_ret)

    # 2. Action-Masked Random Evaluation
    for _ in range(ep_per_seed):
      obs, _ = env.reset(seed=seed)
      done = False
      ep_ret = 0.0
      while not done:
        mask = env.action_masks()
        valid = np.where(mask)[0] if np.any(mask) else np.arange(env.action_space.n)
        action = np.random.choice(valid)
        obs, rew, term, trunc, _ = env.step(action)
        ep_ret += rew
        done = term or trunc
      results["Action-Masked Random"].append(ep_ret)

    # 3. Unconstrained Random Evaluation
    for _ in range(ep_per_seed):
      obs, _ = env.reset(seed=seed)
      done = False
      ep_ret = 0.0
      while not done:
        action = env.action_space.sample()
        obs, rew, term, trunc, _ = env.step(action)
        ep_ret += rew
        done = term or trunc
      results["Unconstrained Random"].append(ep_ret)

    # 4. Greedy Oracle Evaluation
    for _ in range(ep_per_seed):
      obs, _ = env.reset(seed=seed)
      done = False
      ep_ret = 0.0
      while not done:
        mask = env.action_masks()
        valid = np.where(mask)[0] if np.any(mask) else np.arange(env.action_space.n)
        best_act = valid[0]
        best_rew = -float("inf")
        # Evaluate candidate instantaneous yields
        for a in valid:
          c_name = env.crop_labels[a].strip().lower()
          tot_m = int(env.crop_months_to_grow.get(c_name, env.min_cycle)) + 1
          f = env.current_state[:env.n_yield_features].copy().reshape(1, -1)
          f[0, 8:13] = 0.0
          col = f"categorical__Crop_Type_{env.crop_labels[a]}"
          if col in env.obs_idx:
            f[0, env.obs_idx[col]] = 1.0
          y = max(0.0, float(env.yield_model.predict(f, is_preprocesed=True)[0]))
          rev = y * 1000 * env.price_model.predict(c_name, env.passed_months + tot_m)
          costs, _ = env.get_costs(a, tot_m)
          cand_rew = (rev - costs) / tot_m / 100.0
          if cand_rew > best_rew:
            best_rew = cand_rew
            best_act = a
        obs, rew, term, trunc, _ = env.step(best_act)
        ep_ret += rew
        done = term or trunc
      results["Greedy Oracle"].append(ep_ret)

  return results, dqn_actions

def generate_policy_evaluation_plots(results, dqn_actions, crop_labels, output_path="notebooks/images/dqn_policy_evaluation.png"):
  fig, axes = plt.subplots(1, 3, figsize=(20, 5), dpi=300)

  # 1. Benchmark Bar Chart
  names = list(results.keys())
  means = [np.mean(results[k]) for k in names]
  stds = [np.std(results[k]) for k in names]
  colors = ["#999999", "#3182bd", "#2ca02c", "#ff7f0e"]

  bars = axes[0].bar(names, means, yerr=stds, capsize=6, color=colors, alpha=0.85, width=0.55)
  axes[0].set_ylabel("Mean Cumulative Return (Episodic)", fontsize=11)
  axes[0].set_title("Policy Performance Benchmark", fontsize=12, fontweight="bold")
  axes[0].grid(True, linestyle="--", alpha=0.5, axis="y")
  for b, m in zip(bars, means):
    axes[0].text(b.get_x() + b.get_width() / 2.0, m + max(means) * 0.03, f"{m:.2f}", ha="center", va="bottom", fontweight="bold")

  # 2. Return Distribution (Boxplot)
  data = [results[k] for k in names]
  axes[1].boxplot(data, tick_labels=[n.replace(" ", "\n") for n in names], patch_artist=True,
                  boxprops=dict(facecolor="#e0f3f8", color="#02818a"),
                  medianprops=dict(color="#d73027", linewidth=2))
  axes[1].set_ylabel("Episodic Return Distribution", fontsize=11)
  axes[1].set_title("Return Variance & Risk Profile", fontsize=12, fontweight="bold")
  axes[1].grid(True, linestyle="--", alpha=0.5, axis="y")

  # 3. Action Selection Distribution
  total_acts = len(dqn_actions)
  counts = Counter(dqn_actions)
  labels = crop_labels
  shares = [100.0 * counts[i] / total_acts for i in range(len(labels))]

  bar_colors = ["#2b83ba", "#abdda4", "#ffffbf", "#fdae61", "#d7191c"]
  axes[2].bar(labels, shares, color=bar_colors[:len(labels)], edgecolor="black", alpha=0.85, width=0.5)
  axes[2].set_ylabel("Selection Frequency (%)", fontsize=11)
  axes[2].set_title("DQN Action Allocation across Crops", fontsize=12, fontweight="bold")
  axes[2].set_ylim(0, max(shares) * 1.25 if shares else 100)
  for i, v in enumerate(shares):
    axes[2].text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold")
  axes[2].grid(True, linestyle="--", alpha=0.5, axis="y")

  plt.tight_layout()
  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  plt.savefig(output_path, bbox_inches="tight")
  plt.close()
  print(f"Saved: {output_path}")

def generate_climate_decision_map(env, agent, output_path="notebooks/images/dqn_climate_decision_map.png"):
  print("[3/4] Generating Pedoclimatic Decision Map (Temperature vs Rainfall)...")
  temp_range = np.linspace(10.0, 36.0, 40)
  rain_range = np.linspace(300.0, 2600.0, 40)
  grid = np.zeros((len(rain_range), len(temp_range)))

  # Base state template
  base_state, _ = env.reset(seed=123)

  for i, r in enumerate(rain_range):
    for j, t in enumerate(temp_range):
      test_state = base_state.copy()
      test_state[env.obs_idx["Temperature"]] = t
      test_state[env.obs_idx["Rainfall"]] = r
      env.current_state = test_state.copy()
      mask = env.action_masks()
      act, _ = agent.predict(test_state, deterministic=True, action_masks=[mask])
      grid[i, j] = int(act)

  fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
  try:
    cmap = plt.get_cmap("tab10", len(env.crop_labels))
  except Exception:
    import matplotlib
    cmap = matplotlib.colormaps["tab10"].resampled(len(env.crop_labels))
  cax = ax.imshow(grid, origin="lower", extent=[10, 36, 300, 2600], aspect="auto", cmap=cmap, alpha=0.85)

  cbar = fig.colorbar(cax, ax=ax, ticks=range(len(env.crop_labels)))
  cbar.ax.set_yticklabels(env.crop_labels)
  cbar.set_label("Recommended Crop Selection", fontsize=11, fontweight="bold")

  ax.set_title("DQN Climate Policy Decision Map (Rainfall vs. Temperature)", fontsize=13, fontweight="bold")
  ax.set_xlabel("Mean Temperature (°C)", fontsize=11)
  ax.set_ylabel("Annual Rainfall (mm)", fontsize=11)
  ax.grid(True, linestyle="--", alpha=0.3, color="white")

  plt.tight_layout()
  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  plt.savefig(output_path, bbox_inches="tight")
  plt.close()
  print(f"Saved: {output_path}")

def generate_multi_season_rotation_audit(env, agent, output_path="notebooks/images/dqn_rotation_and_soil_audit.png"):
  print("[4/4] Generating Multi-Season Crop Rotation and Soil Depletion Audit...")
  # Simulate 3 illustrative episodes with different reference climates
  fig, axes = plt.subplots(1, 3, figsize=(21, 5), dpi=300)

  palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
  crop_to_color = {c: palette[i % len(palette)] for i, c in enumerate(env.crop_labels)}

  for ep_idx in range(3):
    obs, _ = env.reset(seed=ep_idx * 55 + 10)
    done = False
    months = [0]
    n_levels = [obs[env.obs_idx["N"]]]
    p_levels = [obs[env.obs_idx["P"]]]
    k_levels = [obs[env.obs_idx["K"]]]
    profits = [0.0]
    ep_history = []

    while not done:
      mask = env.action_masks()
      act, _ = agent.predict(obs, deterministic=True, action_masks=[mask])
      obs, rew, term, trunc, info = env.step(act)
      c_label = env.crop_labels[int(act)]
      ep_history.append((c_label, info["passed_months"]))
      months.append(info["passed_months"])
      n_levels.append(obs[env.obs_idx["N"]])
      p_levels.append(obs[env.obs_idx["P"]])
      k_levels.append(obs[env.obs_idx["K"]])
      profits.append(profits[-1] + info["net_profit"])
      done = term or trunc

    # Plot on panel
    ax = axes[ep_idx]
    ax2 = ax.twinx()

    # Nutrient trajectories
    ax.plot(months, n_levels, color="#2b83ba", linewidth=2, linestyle="-", label="Nitrogen (N)")
    ax.plot(months, p_levels, color="#fdae61", linewidth=2, linestyle="--", label="Phosphorus (P)")
    ax.plot(months, k_levels, color="#abdda4", linewidth=2, linestyle="-.", label="Potassium (K)")
    ax.set_ylabel("Soil Macronutrients (kg/ha)", fontsize=10, color="#2b83ba")
    ax.set_xlabel("Elapsed Horizon (Months)", fontsize=10)

    # Cumulative profit trajectory
    ax2.plot(months, profits, color="#2ca02c", linewidth=2.5, label="Cumulative Profit ($)")
    ax2.set_ylabel("Cumulative Net Profit ($)", fontsize=10, color="#2ca02c")

    # Annotate crops along timeline
    prev_m = 0
    for c_name, end_m in ep_history:
      mid_m = (prev_m + end_m) / 2.0
      ax.axvspan(prev_m, end_m, color=crop_to_color[c_name], alpha=0.12)
      ax.text(mid_m, max(n_levels) * 0.95, c_name, ha="center", va="top", fontsize=9, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="none"))
      prev_m = end_m

    ax.set_title(f"Episode {ep_idx + 1}: Rotation Sequence & Soil Dynamics", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    if ep_idx == 0:
      lines1, labels1 = ax.get_legend_handles_labels()
      lines2, labels2 = ax2.get_legend_handles_labels()
      ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8, frameon=True)

  plt.tight_layout()
  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  plt.savefig(output_path, bbox_inches="tight")
  plt.close()
  print(f"Saved: {output_path}")

def main():
  print("Initializing Environment and Surrogate Model for Graphics Generation...")
  model = Model("xgb_regressor.pkl", "preprocessor.pkl")
  model.load("models")
  env = CropRecommendationEnv(model=model)

  checkpoint_path = "models/check_points/dqn_crop_model.pkl"
  print(f"Loading trained DQN agent from {checkpoint_path}...")
  agent = create_dqn_agent(env)
  agent = agent.load(checkpoint_path, env=env)

  # 1. Training Curves (from TensorBoard logs)
  generate_training_curves()

  # 2. Policy Evaluation Benchmark
  results, dqn_actions = run_policy_benchmark(env, agent, n_episodes=120)
  generate_policy_evaluation_plots(results, dqn_actions, env.crop_labels)

  # 3. Pedoclimatic Decision Surface
  generate_climate_decision_map(env, agent)

  # 4. Multi-Season Rotation and Soil Dynamics
  generate_multi_season_rotation_audit(env, agent)

  print("\nAudit graphics successfully generated in notebooks/images/!")

if __name__ == "__main__":
  main()
