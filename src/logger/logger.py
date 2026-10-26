# src/logger/logger.py
import os
import pandas as pd
from collections import Counter
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter

class MetricsHistoryWriter(KVWriter):
  """
  Custom logger writer that captures tabular metrics dumped by Stable-Baselines3.
  """
  def __init__(self):
    self.records = []

  def write(self, key_values, key_excluded, step=0):
    row = {"step": step}
    # Provide clean column names (e.g. ep_rew_mean) and raw names (e.g. rollout/ep_rew_mean)
    for k, v in key_values.items():
      clean_k = k.split("/")[-1]
      row[clean_k] = v
      row[k] = v
    self.records.append(row)

  def close(self):
    pass

class TerminationLoggerCallback(BaseCallback):
  """
  Logs step termination reasons and failure modes during training,
  and compiles all training metrics into a pandas DataFrame and CSV file.
  """
  def __init__(self, check_freq=1000, verbose=0, csv_path="logs/training_metrics.csv"):
    super().__init__(verbose)
    self.check_freq = check_freq
    self.csv_path = csv_path
    self.termination_reasons = Counter()
    self.min_failure_prints = 0
    self.max_failure_prints = self.min_failure_prints + 200
    self.failure_print_count = 0
    self.writer = MetricsHistoryWriter()
    self.df = None

  def _on_training_start(self):
    if self.writer not in self.logger.output_formats:
      self.logger.output_formats.append(self.writer)

  def _on_step(self) -> bool:
    for info in self.locals.get("infos", []):
      if info.get("failure") == "not_enough_months":
        if self.min_failure_prints < self.failure_print_count < self.max_failure_prints:
          prev = [c["crop"] + " -- " + str(c["duration"]) for c in info.get("crop_history", [])]
          print(
            f"\n[Budget Overflow Event] Step: {self.n_calls} | "
            f"Crop: {info['crop']} | "
            f"Passed Months: {info['passed_months']} | "
            f"Total Months: {info['total_cycle_months']} | "
            f"Target Months: {info['target_months']} | "
            f"Prior Crops: {prev}"
          )
        self.failure_print_count += 1

      if "failure" in info:
        self.termination_reasons[info["failure"]] += 1

      # Check if this step caused an episode termination
      dones = self.locals.get("dones", [False])
      if any(dones):
        reason = info.get("failure", "natural_completion (target_reached)")
        self.termination_reasons[f"TERMINATION_{reason}"] += 1

    # Periodically log to console / TensorBoard
    if self.n_calls % self.check_freq == 0:
      print(f"\n--- [Step {self.n_calls}] Cumulative Failure / Exit Stats ---")
      for k, v in self.termination_reasons.items():
        print(f"  {k}: {v}")
        self.logger.record(f"custom/{k}", v)

    return True

  def _on_training_end(self):
    if self.writer.records:
      raw_df = pd.DataFrame(self.writer.records)
      # Arrange clean, intuitive column order
      preferred = [
        "step",
        "total_timesteps",
        "episodes",
        "ep_rew_mean",
        "ep_len_mean",
        "exploration_rate",
        "loss",
        "learning_rate",
        "fps",
        "time_elapsed"
      ]
      ordered_cols = [c for c in preferred if c in raw_df.columns]
      other_clean = [c for c in raw_df.columns if c not in ordered_cols and "/" not in c]
      prefix_cols = [c for c in raw_df.columns if "/" in c]
      self.df = raw_df[ordered_cols + other_clean + prefix_cols]

      if self.csv_path:
        os.makedirs(os.path.dirname(self.csv_path) or ".", exist_ok=True)
        self.df.to_csv(self.csv_path, index=False)
        print(f"\n[Training Finished] Process metrics saved to CSV: {self.csv_path} ({len(self.df)} rows, {len(self.df.columns)} columns)")

  def get_dataframe(self) -> pd.DataFrame:
    return self.df

TrainingMetricsCallback = TerminationLoggerCallback