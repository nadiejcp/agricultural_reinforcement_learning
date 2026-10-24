import os
from prophet.serialize import model_from_json
from consults.consult_database import db
import pandas as pd

class Price_Model:
  def __init__(self, total_months=36):
    self.models = {}
    self.precomputed_values = {}
    self.load_models()
    self.precompute_all(total_months)

  def load_models(self):
    crops = db.get_crop_prices_and_costs()
    for crop in crops:
      self.load(crop)

  def load(self, crop):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    self.models[crop['name'].lower()] = self.load_from_file(os.path.join(root, 'models', f"prophet_{crop['name'].lower()}.pkl"))

  def load_from_file(self, path):
    with open(path, "r", encoding="utf-8") as f:
      return model_from_json(f.read())

  def precompute_all(self, total_months):
    for crop, model in self.models.items():
      future = model.make_future_dataframe(periods=total_months, freq='MS', include_history=False)
      self.precomputed_values[crop] = model.predict(future)

    dict_key = {}
    for crop, model in self.precomputed_values.items():
      dict_key[crop] = model['yhat'].to_list()
    df = pd.DataFrame(dict_key)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    df.to_csv(os.path.join(root, 'data', 'precomputed_values.csv'), index=False)

  def predict(self, crop_name, future_steps):
    if future_steps <= len(self.precomputed_values[crop_name.lower()]['yhat']):
      return float(self.precomputed_values[crop_name.lower()]['yhat'][future_steps - 1])
    else:
      future = self.models[crop_name.lower()].make_future_dataframe(periods=future_steps, freq='MS', include_history=False)
      forecast = self.models[crop_name.lower()].predict(future)
      return float(forecast['yhat'].iloc[-1])
