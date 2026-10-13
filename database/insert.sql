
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
