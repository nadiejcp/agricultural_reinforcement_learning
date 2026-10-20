-- Active: 1786414986220@@127.0.0.1@3306@agricultural_reinforcement_learning

INSERT INTO crops (id, name, description, months_to_grow)
VALUES
(1, 'Maize', 'Maize is a cereal grain.', 4),
(2, 'Potato', 'Potato is a root vegetable.', 3),
(3, 'Rice', 'Rice is a cereal grain.', 5),
(4, 'Sugarcane', 'Sugarcane is a fiber crop.', 12),
(5, 'Wheat', 'Wheat is a cereal grain.', 4);

INSERT INTO costs (crop_id, units, surface, surface_units, price_per_unit, units_produced, units_required, source, year)
VALUES
(1, 'quintal', 1, 'ha', 18.26, 160, 1, 'https://sipa.agricultura.gob.ec/index.php/precios-de-productos-agricolas/tableros-precios-maiz', 2026),
(2, 'quintal', 1, 'ha', 38, 300, 20, 'https://laprensa.com.ec/el-quintal-de-papa-esta-en-38-dolares/#:~:text=El%20quintal%20de%20papa%20est%C3%A1%20en%2038%20d%C3%B3lares,que%20representa%20un%20incremento%20de%20hasta%20el%2040%25.', 2026),
(3, 'quintal', 1, 'ha', 36, 73, 3, 'https://wikifarmer.com/library/es/article/sembrar-arroz-requisitos-para-siembra-cantidad-de-semillas', 2026),
(4, 'quintal', 1, 'ha', 41.18, 120, 0.5, 'https://ingenieroagroindustrial.com/cultivo-de-cana-de-azucar/#:~:text=Un%20cultivo%20de%20ca%C3%B1a%20de%20az%C3%BAcar%20bien%20manejado,fisiol%C3%B3gica%20y%20contiene%20el%20mayor%20nivel%20de%20sacarosa.', 2026),
(5, 'quintal', 1, 'ha', 23, 59, 3, 'https://www.eluniverso.com/noticias/economia/industria-importa-el-99-del-trigo-para-cubrir-la-demanda-interna-consumo-per-capita-de-los-ecuatorianos-ronda-los-39-kg-nota/#:~:text=El%2027%20de%20septiembre%20pasado%20el%20Consejo%20Consultivo,despu%C3%A9s%20de%20m%C3%A1s%20de%20diez%20a%C3%B1os%20sin%20modificaciones.', 2026);

INSERT INTO weather (id, name, description, unit)
VALUES
(1, 'Temperature', 'Temperature is a measure of heat.', 'C'),
(2, 'Humidity', 'Humidity is the amount of water vapor in the air.', '%'),
(3, 'Rainfall', 'Rainfall is the amount of precipitation.', 'mm'),
(4, 'Soil pH', 'Soil pH is a measure of soil acidity.', 'pH'),
(5, 'Solar Radiation', 'Solar radiation is the amount of solar energy.', 'W/m^2'),
(6, 'Wind Speed', 'Wind speed is the speed of the wind.', 'm/s'),
(7, 'Soil Moisture', 'Soil moisture is the amount of water in the soil.', '%');

INSERT INTO weather_limits (crop_id, weather_id, limit_min, limit_max)
VALUES
(1, 1, 20, 30),
(1, 2, 50, 75),
(1, 3, 500, 800),
(1, 4, 5.8, 7.0),
(1, 7, 65, 85),
(2, 1, 15, 20),
(2, 2, 60, 85),
(2, 3, 400, 700),
(2, 4, 5.0, 6.5),
(2, 7, 70, 85),
(3, 1, 25, 33),
(3, 2, 70, 85),
(3, 3, 900, 2000),
(3, 4, 5.5, 7.0),
(3, 7, 95, 100),
(4, 1, 24, 30),
(4, 2, 60, 85),
(4, 3, 1500, 2500),
(4, 4, 6.0, 7.5),
(4, 7, 70, 85),
(5, 1, 15, 22),
(5, 2, 50, 70),
(5, 3, 450, 650),
(5, 4, 6.0, 7.5),
(5, 7, 60, 80);

INSERT INTO nutrients (id, name, description, unit)
VALUES
(1, 'Nitrogen', 'Nitrogen is a nutrient that is essential for the growth of plants.', 'kg/ha'),
(2, 'Phosphorus', 'Phosphorus is a nutrient that is essential for the growth of plants.', 'kg/ha'),
(3, 'Potassium', 'Potassium is a nutrient that is essential for the growth of plants.', 'kg/ha');

INSERT INTO nutrient_consumption (crop_id, nutrient_id, min_amount, max_amount)
VALUES
(1, 1, 150, 220),
(1, 2, 60, 90),
(1, 3, 140, 200),
(2, 1, 140, 200),
(2, 2, 50, 75),
(2, 3, 200, 320),
(3, 1, 100, 160),
(3, 2, 35, 60),
(3, 3, 120, 180),
(4, 1, 180, 300),
(4, 2, 60, 120),
(4, 3, 250, 450),
(5, 1, 100, 150),
(5, 2, 40, 60),
(5, 3, 80, 140);

INSERT INTO fertilizers (id, name, description, value_in_market, units)
VALUES
(1, 'Urea', 'Urea is a fertilizer that is rich in nitrogen.', 0.5435, 'kg'),
(2, 'Fosfato Diamónico - DAP', 'DAP is a fertilizer that is rich in phosphorus and nitrogen.', 0.7287, 'kg'),
(3, 'Muriato de Potasio - MOP', 'MOP is a fertilizer that is rich in potassium.', 0.3865, 'kg');

INSERT INTO fertilizer_composition (fertilizer_id, nutrient_id, percentage_of_nutrient)
VALUES
(1, 1, 46),
(2, 1, 18),
(2, 2, 46),
(3, 3, 60);