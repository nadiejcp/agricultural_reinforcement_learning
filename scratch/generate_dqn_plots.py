import os
import sys
sys.path.insert(0, os.getcwd())
import matplotlib.pyplot as plt
import numpy as np
import tensorboard.backend.event_processing.event_accumulator as ea

log_dir = "logs/dqn_tensorboard/DQN_5"
acc = ea.EventAccumulator(log_dir)
acc.Reload()

# Extract scalars
scalars = {}
for tag in ['rollout/ep_rew_mean', 'train/loss', 'rollout/exploration_rate']:
    events = acc.Scalars(tag)
    scalars[tag] = {
        'steps': np.array([e.step for e in events]),
        'values': np.array([e.value for e in events])
    }

# Set styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5), dpi=300)

# 1. Reward Curve
steps_rew = scalars['rollout/ep_rew_mean']['steps']
vals_rew = scalars['rollout/ep_rew_mean']['values']
ax1.plot(steps_rew, vals_rew, color='#1b7837', linewidth=2, label='DQN Rolling Mean Reward')
ax1.axhline(y=30.59, color='#d95f02', linestyle='--', linewidth=1.5, label='Oracle Optimal (30.59)')
ax1.axhline(y=10.13, color='#7570b3', linestyle=':', linewidth=1.5, label='Random Policy (10.13)')
ax1.set_title('DQN Episode Mean Reward Trajectory', fontsize=12, fontweight='bold')
ax1.set_xlabel('Environment Timesteps', fontsize=11)
ax1.set_ylabel('Scaled Reward (Net Profit / 100)', fontsize=11)
ax1.legend(loc='lower right', frameon=True)
ax1.grid(True, linestyle='--', alpha=0.5)

# 2. Loss Curve
steps_loss = scalars['train/loss']['steps']
vals_loss = scalars['train/loss']['values']
# Apply exponential moving average for smoothing loss visualization
smooth_loss = np.convolve(vals_loss, np.ones(50)/50, mode='valid')
smooth_steps = steps_loss[:len(smooth_loss)]
ax2.plot(steps_loss, vals_loss, color='#cccccc', alpha=0.4, label='Raw TD Loss')
ax2.plot(smooth_steps, smooth_loss, color='#b2182b', linewidth=2, label='Smoothed TD Loss (EMA-50)')
ax2.set_yscale('log')
ax2.set_title('Temporal Difference (TD) Loss (Log Scale)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Environment Timesteps', fontsize=11)
ax2.set_ylabel('Huber Loss (Log Scale)', fontsize=11)
ax2.legend(loc='upper right', frameon=True)
ax2.grid(True, linestyle='--', alpha=0.5)

# 3. Exploration Rate
steps_eps = scalars['rollout/exploration_rate']['steps']
vals_eps = scalars['rollout/exploration_rate']['values']
ax3.plot(steps_eps, vals_eps, color='#2166ac', linewidth=2, label='Exploration Rate (ε)')
ax3.axvline(x=15000, color='#666666', linestyle='--', linewidth=1.2, label='Exploration Decay End (15k)')
ax3.set_title('Epsilon-Greedy Schedule', fontsize=12, fontweight='bold')
ax3.set_xlabel('Environment Timesteps', fontsize=11)
ax3.set_ylabel('Epsilon (ε)', fontsize=11)
ax3.legend(loc='upper right', frameon=True)
ax3.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
os.makedirs("notebooks/images", exist_ok=True)
out_fig_path = "notebooks/images/dqn_training_curves.png"
plt.savefig(out_fig_path, bbox_inches='tight')
plt.close()
print(f"Saved figure to {out_fig_path}")

# Second figure: Policy Return Benchmark & Action Allocation
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

# Bar chart of benchmark returns
models = ['Random Baseline', 'DQN Agent (Ours)', 'Oracle Optimal']
means = [10.125, 30.584, 30.591]
stds = [11.779, 0.524, 0.513]
colors = ['#bdbdbd', '#2ca25f', '#fa9fb5']
bars = ax1.bar(models, means, yerr=stds, capsize=6, color=['#7570b3', '#1b7837', '#d95f02'], alpha=0.85, width=0.5)
ax1.set_ylabel('Mean Scaled Return (Reward)', fontsize=11)
ax1.set_title('Policy Evaluation Benchmark (5 Seeds, N=500 per seed)', fontsize=12, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.5, axis='y')
for bar, m in zip(bars, means):
    ax1.text(bar.get_x() + bar.get_width()/2., m + 1.0, f'{m:.2f}', ha='center', va='bottom', fontweight='bold')

# Action allocation pie/bar
crops = ['Sugarcane', 'Cotton', 'Maize', 'Potato', 'Rice', 'Wheat']
shares = [99.8, 0.2, 0.0, 0.0, 0.0, 0.0]
ax2.bar(crops, shares, color=['#1b7837', '#74c476', '#a1d99b', '#c7e9c0', '#e5f5e0', '#f7fcf5'], edgecolor='black', alpha=0.85)
ax2.set_ylabel('Policy Selection Frequency (%)', fontsize=11)
ax2.set_title('DQN Test Action Selection Frequency', fontsize=12, fontweight='bold')
ax2.set_ylim(0, 105)
for i, v in enumerate(shares):
    if v > 0:
        ax2.text(i, v + 2, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.5, axis='y')

plt.tight_layout()
out_eval_path = "notebooks/images/dqn_policy_evaluation.png"
plt.savefig(out_eval_path, bbox_inches='tight')
plt.close()
print(f"Saved evaluation figure to {out_eval_path}")
