
DROP SCHEMA IF EXISTS agricultural_reinforcement_learning;
CREATE SCHEMA agricultural_reinforcement_learning;

USE agricultural_reinforcement_learning;

CREATE TABLE crops (
  id INT PRIMARY KEY AUTO_INCREMENT,
  name VARCHAR(255) NOT NULL,
  description VARCHAR(255) NOT NULL
);

CREATE TABLE costs (
  id INT PRIMARY KEY AUTO_INCREMENT,
  crop_id INT NOT NULL,
  units VARCHAR(10) NOT NULL,
  surface DECIMAL(5, 2) NOT NULL,
  surface_units VARCHAR(10) NOT NULL,
  price_per_unit DECIMAL(5, 2) NOT NULL,
  units_produced DECIMAL(5, 2) NOT NULL,
  units_required DECIMAL(5, 2) NOT NULL,
  source VARCHAR(1000) NOT NULL,
  year INT NOT NULL,
  FOREIGN KEY (crop_id) REFERENCES crops(id)
);
