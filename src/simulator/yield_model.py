
class Model:
  def __init__(self, model_path):
    self.model_path = model_path
    self.model = None

  def load(self, model_path):
    self.model = self.load_model(model_path)

  def predict(self, X):
    return self.model.predict(X)

  def number_of_crops(self):
    return len(self.crops)