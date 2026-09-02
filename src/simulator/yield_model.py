import os 
import joblib

class Model:
  def __init__(self, model_name="yield_surrogate.pkl", preprocesor_name="preprocessor.pkl"):
    self.model_name = model_name
    self.preprocesor_name = preprocesor_name
    self.model = None
    self.preprocesor = None

  def load(self, folder):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    self.model = self.load_from_file(os.path.join(root, folder, self.model_name))
    self.preprocesor = self.load_from_file(os.path.join(root, folder, self.preprocesor_name))

  def load_from_file(self, path):
    return joblib.load(path)

  def predict(self, X, is_preprocesed=False):
    if not is_preprocesed:
      X = self.preprocesor.transform(X)
    return self.model.predict(X)

  def number_of_crops(self):
    return len(self.crops)