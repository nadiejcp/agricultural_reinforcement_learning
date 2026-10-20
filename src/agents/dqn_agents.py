# src/agents/dqn_agent.py
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

def create_dqn_agent(env, tensorboard_log_dir="./logs/dqn_tensorboard/"):
  """
  Creates and configures a DQN agent for single-step contextual decisions.
  """
  # Wrap environment to record episode returns and lengths for logging
  monitored_env = Monitor(env)

  model = DQN(
    policy="MlpPolicy",
    env=monitored_env,
    learning_rate=5e-4,
    buffer_size=50_000,
    learning_starts=1_000,
    batch_size=64,
    gamma=0.95,                    # gamma=0 because there are no future steps (T=1)
    train_freq=1,
    gradient_steps=1,
    target_update_interval=500,
    exploration_initial_eps=1.0,  # Start with pure exploration
    exploration_fraction=0.5,     # Decay exploration over 30% of training
    exploration_final_eps=0.02,   # Maintain 2% exploration
    verbose=1,
    tensorboard_log=tensorboard_log_dir
  )
  return model