from collections import Counter
from stable_baselines3.common.callbacks import BaseCallback

class TerminationLoggerCallback(BaseCallback):
    """
    Logs step termination reasons and failure modes during training.
    """
    def __init__(self, check_freq=1000, verbose=0):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.termination_reasons = Counter()
        self.min_failure_prints = 2900
        self.max_failure_prints = self.min_failure_prints + 200
        self.failure_print_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if info.get("failure") == "not_enough_months":
                if self.failure_print_count > self.min_failure_prints and self.failure_print_count < self.max_failure_prints:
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