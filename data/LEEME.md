# Datos

| Archivo | Descripción |
| --- | --- |
| `Fake.csv`, `True.csv` | Dataset original de Kaggle (*Fake News Detection Datasets*, News _dataset): 23 481 noticias falsas y 21 417 reales. Columnas `title`, `text`, `subject`, `date`. |
| `fake_news_preprocesado.csv.gz` | Dataset final limpio (38 401 noticias, 7 columnas), salida del notebook 1. Comprimido para respetar el límite de 100 MB de GitHub; `pandas.read_csv` lo lee directamente. |
| `particion_ids.csv` | Partición estratificada 70/15/15 (`random_state=42`) compartida por todos los modelos. |

**Diccionario del dataset final**

| Columna | Descripción | ¿Predictor? |
| --- | --- | --- |
| `id_noticia` | Identificador único | No |
| `texto_clasico` | Titular + cuerpo en minúsculas, sin puntuación ni stopwords (se conservan negaciones), lematizado con spaCy. Para TF-IDF y Word2Vec. | Sí |
| `texto_transformer` | Titular + cuerpo limpio y normalizado, con mayúsculas y puntuación. Para DistilBERT. | Sí |
| `label` | 0 = Fake, 1 = Real | Objetivo |
| `clase` | "Fake" / "Real" | Objetivo |
| `subject` | Sección original del portal | **No** (delata la fuente) |
| `fecha` | Fecha de publicación | **No** (delata la fuente) |

Fuente: https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets (corpus ISOT, Ahmed, Traore y Saad, 2017).
