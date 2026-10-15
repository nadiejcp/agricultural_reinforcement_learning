
INSERT INTO crops (id, name, description, months_to_grow)
VALUES
(1, 'Cotton', 'Cotton is a fiber crop.', 6),
(2, 'Maize', 'Maize is a cereal grain.', 4),
(3, 'Potato', 'Potato is a root vegetable.', 3),
(4, 'Rice', 'Rice is a cereal grain.', 5),
(5, 'Sugarcane', 'Sugarcane is a fiber crop.', 12),
(6, 'Wheat', 'Wheat is a cereal grain.', 4);

INSERT INTO costs (crop_id, units, surface, surface_units, price_per_unit, units_produced, units_required, source, year)
VALUES
(1, 'quintal', 1, 'ha', 296, 27, 0.5, 'https://www.selinawamucii.com/es/perspectivas/precios/ecuador/algodon/', 2026),
(2, 'quintal', 1, 'ha', 18.26, 160, 1, 'https://sipa.agricultura.gob.ec/index.php/precios-de-productos-agricolas/tableros-precios-maiz', 2026),
(3, 'quintal', 1, 'ha', 38, 300, 20, 'https://laprensa.com.ec/el-quintal-de-papa-esta-en-38-dolares/#:~:text=El%20quintal%20de%20papa%20est%C3%A1%20en%2038%20d%C3%B3lares,que%20representa%20un%20incremento%20de%20hasta%20el%2040%25.', 2026),
(4, 'quintal', 1, 'ha', 36, 73, 3, 'https://wikifarmer.com/library/es/article/sembrar-arroz-requisitos-para-siembra-cantidad-de-semillas', 2026),
(5, 'quintal', 1, 'ha', 41.18, 120, 0.5, 'https://ingenieroagroindustrial.com/cultivo-de-cana-de-azucar/#:~:text=Un%20cultivo%20de%20ca%C3%B1a%20de%20az%C3%BAcar%20bien%20manejado,fisiol%C3%B3gica%20y%20contiene%20el%20mayor%20nivel%20de%20sacarosa.', 2026),
(6, 'quintal', 1, 'ha', 23, 59, 3, 'https://www.eluniverso.com/noticias/economia/industria-importa-el-99-del-trigo-para-cubrir-la-demanda-interna-consumo-per-capita-de-los-ecuatorianos-ronda-los-39-kg-nota/#:~:text=El%2027%20de%20septiembre%20pasado%20el%20Consejo%20Consultivo,despu%C3%A9s%20de%20m%C3%A1s%20de%20diez%20a%C3%B1os%20sin%20modificaciones.', 2026);

INSERT INTO weather (id, name, description, unit)
VALUES
(1, 'Temperature', 'Temperature is a measure of heat.', 'Celsius'),
(2, 'Humidity', 'Humidity is the amount of water vapor in the air.', 'Percent'),
(3, 'Rainfall', 'Rainfall is the amount of precipitation.', 'Millimeters'),
(4, 'Soil pH', 'Soil pH is a measure of soil acidity.', 'pH'),
(5, 'Solar Radiation', 'Solar radiation is the amount of solar energy.', 'Watts per square meter'),
(6, 'Wind Speed', 'Wind speed is the speed of the wind.', 'Meters per second'),
(7, 'Soil Moisture', 'Soil moisture is the amount of water in the soil.', 'Percent');

INSERT INTO weather_limits (crop_id, weather_id, limit_min, limit_max)
VALUES
(1, 1, 25, 32),
(1, 2, 50, 70),
(1, 3, 700, 1300),
(1, 4, 5.8, 7.5),
(1, 7, 60, 80),
(2, 1, 20, 30),
(2, 2, 50, 75),
(2, 3, 500, 800),
(2, 4, 5.8, 7.0),
(2, 7, 65, 85),
(3, 1, 15, 20),
(3, 2, 60, 85),
(3, 3, 400, 700),
(3, 4, 5.0, 6.5),
(3, 7, 70, 85),
(4, 1, 25, 33),
(4, 2, 70, 85),
(4, 3, 900, 2000),
(4, 4, 5.5, 7.0),
(4, 7, 95, 100),
(5, 1, 24, 30),
(5, 2, 60, 85),
(5, 3, 1500, 2500),
(5, 4, 6.0, 7.5),
(5, 7, 70, 85),
(6, 1, 15, 22),
(6, 2, 50, 70),
(6, 3, 450, 650),
(6, 4, 6.0, 7.5),
(6, 7, 60, 80);

INSERT INTO nutrients (id, name, description, unit)
VALUES
(1, 'Nitrogen', 'Nitrogen is a nutrient that is essential for the growth of plants.', 'Kilograms per hectare'),
(2, 'Phosphorus', 'Phosphorus is a nutrient that is essential for the growth of plants.', 'Kilograms per hectare'),
(3, 'Potassium', 'Potassium is a nutrient that is essential for the growth of plants.', 'Kilograms per hectare');

INSERT INTO nutrient_consumption (crop_id, nutrient_id, min_amount, max_amount)
VALUES
(1, 1, 120, 180),
(1, 2, 40, 60),
(1, 3, 120, 160),
(2, 1, 150, 220),
(2, 2, 60, 90),
(2, 3, 140, 200),
(3, 1, 140, 200),
(3, 2, 50, 75),
(3, 3, 200, 320),
(4, 1, 100, 160),
(4, 2, 35, 60),
(4, 3, 120, 180),
(5, 1, 180, 300),
(5, 2, 60, 120),
(5, 3, 250, 450),
(6, 1, 100, 150),
(6, 2, 40, 60),
(6, 3, 80, 140);
