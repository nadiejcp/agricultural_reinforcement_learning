import os 
import joblib
from consults.consult_database import db

class Price_Model:
  def __init__(self):
    self.models = {}
    self.load_models()

  def load_models(self):
    crops = db.get_crop_prices_and_costs()
    for crop in crops:
      self.load(crop)

  def load(self, crop):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    self.models[crop['name']] = self.load_from_file(os.path.join(root, 'models', f"prophet_{crop['name'].lower()}.pkl"))

  def load_from_file(self, path):
    return joblib.load(path)

  def predict(self, crop_name, future_steps):
    future = self.models[crop_name].make_future_dataframe(periods=future_steps, freq='MS', include_history=False)
    forecast = self.models[crop_name].predict(future)
    return float(forecast['yhat'].iloc[-1])
