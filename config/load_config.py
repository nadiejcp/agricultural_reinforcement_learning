import os
import yaml

def load_config(config_path=None):
  if config_path is None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
      os.path.join(base_dir, "config.yaml"),
      os.path.join(os.getcwd(), "config", "config.yaml"),
      "config.yaml"
    ]
    for candidate in candidates:
      if os.path.exists(candidate):
        config_path = candidate
        break

  try:
    with open(config_path or "config.yaml", 'r') as file:
      config = yaml.safe_load(file)
    return config
  except Exception as e:
    print(f"Error loading config: {e}")
    return None

config = load_config()