import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

class ActionMaskedDQN(DQN):
  """
  DQN variant that respects action_masks from the environment during exploration and exploitation.
  """
  def _sample_action(self, learning_starts: int, action_noise=None, n_envs: int = 1):
    try:
      masks = self.env.env_method("action_masks")
    except Exception:
      masks = [None] * n_envs

    if self.num_timesteps < learning_starts:
      actions = []
      for i in range(n_envs):
        m = masks[i]
        valid = np.where(m)[0] if (m is not None and np.any(m)) else np.arange(self.action_space.n)
        actions.append(np.random.choice(valid))
      unscaled_action = np.array(actions)
    else:
      unscaled_action, _ = self.predict(self._last_obs, deterministic=False, action_masks=masks)

    return unscaled_action, unscaled_action

  def predict(self, observation, state=None, episode_start=None, deterministic=False, action_masks=None):
    if action_masks is None:
      try:
        action_masks = self.env.env_method("action_masks")
      except Exception:
        action_masks = None

    if not deterministic and np.random.rand() < self.exploration_rate:
      if action_masks is not None:
        actions = []
        for i in range(len(action_masks)):
          m = action_masks[i]
          valid = np.where(m)[0] if (m is not None and np.any(m)) else np.arange(self.action_space.n)
          actions.append(np.random.choice(valid))
        return np.array(actions), state
      return np.array(self.action_space.sample()), state

    obs_tensor, _ = self.policy.obs_to_tensor(observation)
    with th.no_grad():
      q_values = self.policy.q_net(obs_tensor)
      if action_masks is not None:
        masks_tensor = th.as_tensor(np.array(action_masks), device=q_values.device, dtype=th.bool)
        if masks_tensor.ndim == 1:
          masks_tensor = masks_tensor.unsqueeze(0)
        for i, m in enumerate(masks_tensor):
          if th.any(m):
            q_values[i, ~m] = -float("inf")
      actions = q_values.argmax(dim=1).cpu().numpy()
      if not self.policy.is_vectorized_observation(observation):
        actions = actions[0]
    return actions, state

def create_dqn_agent(env, tensorboard_log_dir="./logs/dqn_tensorboard/"):
  """
  Creates and configures an ActionMaskedDQN agent for contextual decisions.
  """
  # Wrap environment to record episode returns and lengths for logging
  monitored_env = Monitor(env)

  model = ActionMaskedDQN(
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