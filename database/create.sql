
DROP SCHEMA IF EXISTS crops;
CREATE SCHEMA crops;

USE crops;

CREATE TABLE crops (
  id INT PRIMARY KEY AUTO_INCREMENT,
  name VARCHAR(255) NOT NULL,
  description VARCHAR(255) NOT NULL
);

CREATE TABLE costs (
  id INT PRIMARY KEY AUTO_INCREMENT,
  crop_id INT NOT NULL,
  units VARCHAR(10) NOT NULL,
  price_per_unit DECIMAL(5, 2) NOT NULL,
  units_produced_per_acre DECIMAL(3, 2) NOT NULL,
  units_required_per_acre DECIMAL(3, 2) NOT NULL,
  source VARCHAR(255) NOT NULL,
  year INT NOT NULL,
  FOREIGN KEY (crop_id) REFERENCES crops(id)
);
