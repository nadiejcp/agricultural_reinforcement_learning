-- Active: 1786414986220@@127.0.0.1@3306

DROP SCHEMA IF EXISTS agricultural_reinforcement_learning;
CREATE SCHEMA agricultural_reinforcement_learning;

USE agricultural_reinforcement_learning;

CREATE TABLE crops (
  id INT PRIMARY KEY AUTO_INCREMENT,
  name VARCHAR(255) NOT NULL,
  description VARCHAR(255) NOT NULL,
  months_to_grow INT NOT NULL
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

CREATE TABLE weather (
  id INT PRIMARY KEY AUTO_INCREMENT,
  name VARCHAR(255) NOT NULL,
  description VARCHAR(255) NOT NULL,
  unit VARCHAR(10) NOT NULL
);

CREATE TABLE weather_limits (
  id INT PRIMARY KEY AUTO_INCREMENT,
  crop_id INT NOT NULL,
  weather_id INT NOT NULL,
  limit_min DECIMAL(6, 2) NOT NULL,
  limit_max DECIMAL(6, 2) NOT NULL,
  FOREIGN KEY (crop_id) REFERENCES crops(id),
  FOREIGN KEY (weather_id) REFERENCES weather(id)
);

CREATE TABLE nutrients (
  id INT PRIMARY KEY AUTO_INCREMENT,
  name VARCHAR(255) NOT NULL,
  description VARCHAR(255) NOT NULL,
  unit VARCHAR(10) NOT NULL
);

CREATE TABLE nutrient_consumption (
  id INT PRIMARY KEY AUTO_INCREMENT,
  crop_id INT NOT NULL,
  nutrient_id INT NOT NULL,
  min_amount DECIMAL(5, 2) NOT NULL,
  max_amount DECIMAL(5, 2) NOT NULL,
  FOREIGN KEY (crop_id) REFERENCES crops(id),
  FOREIGN KEY (nutrient_id) REFERENCES nutrients(id)
);

CREATE TABLE fertilizers (
  id INT PRIMARY KEY AUTO_INCREMENT,
  name VARCHAR(255) NOT NULL,
  description VARCHAR(255) NOT NULL,
  value_in_market DECIMAL(5, 2) NOT NULL,
  units VARCHAR(10) NOT NULL
);

CREATE TABLE fertilizer_composition (
  id INT PRIMARY KEY AUTO_INCREMENT,
  fertilizer_id INT NOT NULL,
  nutrient_id INT NOT NULL,
  percentage_of_nutrient DECIMAL(5, 2) NOT NULL,
  FOREIGN KEY (fertilizer_id) REFERENCES fertilizers(id),
  FOREIGN KEY (nutrient_id) REFERENCES nutrients(id)
);