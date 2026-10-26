import mysql.connector
from config.load_config import load_config

class ConsultDatabase:
  def __init__(self, auto_connect=True):
    self.config = load_config()
    self.connection = None
    self.cursor = None
    if auto_connect:
      try:
        self.connect()
      except Exception as e:
        print(f"Warning: Could not connect to database: {e}")

  def connect(self):
    if not self.config or 'database' not in self.config:
      raise ValueError("Database configuration not found")
    self.connection = mysql.connector.connect(
      host=self.config['database']['host'],
      port=self.config['database']['port'],
      database=self.config['database']['database'],
      user=self.config['database']['user'],
      password=self.config['database']['password']
    )
    self.cursor = self.connection.cursor(dictionary=True)

  def disconnect(self):
    if self.cursor:
      self.cursor.close()
    if self.connection:
      self.connection.close()

  def consult_all(self, query, params=None):
    if not self.cursor:
      self.connect()
    self.cursor.execute(query, params or ())
    return self.cursor.fetchall()

  def consult_one(self, query, params=None):
    if not self.cursor:
      self.connect()
    self.cursor.execute(query, params or ())
    return self.cursor.fetchone()

  def get_crop_prices_and_costs(self):
    query = """
      SELECT c.name, c.months_to_grow, co.units_required
      FROM crops c
      LEFT JOIN costs co ON c.id = co.crop_id
      ORDER BY c.id
    """
    return self.consult_all(query)

  def get_crop_nutrient_consumption(self):
    query = """
      SELECT nc.crop_id, c.name AS crop_name, nc.nutrient_id, n.name AS nutrient_name, nc.min_amount, nc.max_amount
      FROM nutrient_consumption nc
      JOIN crops c ON nc.crop_id = c.id
      JOIN nutrients n ON nc.nutrient_id = n.id
      ORDER BY nc.crop_id, nc.nutrient_id
    """
    return self.consult_all(query)

  def get_crop_weather_limits(self, crop_name):
    query = """
      SELECT w.name as name, w.unit, wl.limit_min as v_min, wl.limit_max as v_max
      FROM weather_limits wl
      JOIN weather w ON wl.weather_id = w.id
      JOIN crops c ON c.id = wl.crop_id
      WHERE c.name = %s
    """
    return self.consult_all(query, (crop_name,))

  def get_fertilizer_prices(self):
    query = """
      SELECT v.value_in_market, n.name as nutrient, fc.percentage_of_nutrient as p, v.name as fertilizer
      FROM fertilizers v
      JOIN fertilizer_composition fc ON v.id = fc.fertilizer_id
      JOIN nutrients n ON fc.nutrient_id = n.id
    """
    return self.consult_all(query)
  
  def insert(self, query, params=None):
    if not self.cursor:
      self.connect()
    self.cursor.execute(query, params or ())
    self.connection.commit()

  def update(self, query, params=None):
    if not self.cursor:
      self.connect()
    self.cursor.execute(query, params or ())
    self.connection.commit()

  def delete(self, query, params=None):
    if not self.cursor:
      self.connect()
    self.cursor.execute(query, params or ())
    self.connection.commit()

db = ConsultDatabase(auto_connect=True)
