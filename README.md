# CC219-TP-TF-2026-2-CC92 · Analizador de veracidad y tono emocional de noticias

Trabajo final del curso **CC219 – Aplicaciones de Data Science** (UPC, ciclo 2026-02).

## Objetivo

Aplicar minería de textos y NLP para construir un analizador que ayude a usuarios y moderadores a filtrar contenido engañoso o polarizado, respondiendo tres preguntas de clasificación/predicción:

1. **Veracidad (P1):** ¿qué representación y algoritmo clasifican mejor una noticia como real o falsa? Se comparan TF-IDF + SVM lineal, Word2Vec + XGBoost, Word2Vec + SVM (RBF) y DistilBERT con ajuste fino.
2. **Veracidad en tres niveles (P2):** ¿se puede graduar la salida en *confiable*, *dudosa* o *bulo* según la probabilidad del modelo?
3. **Polaridad emocional (P3):** ¿qué emoción domina en cada noticia (enojo, miedo, alegría, sorpresa o neutral) y permite el perfil emocional predecir la veracidad?

## Integrantes

- Claudia Valeria Belledonne Espinoza (U202210259)
- Jairo Luis Orihuela Paredes (U202319900)

## Dataset

[Fake News Detection Datasets](https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets) (Kaggle, corpus ISOT de la Universidad de Victoria). Tiene 44 898 noticias en inglés: 21 417 reales de Reuters y 23 481 falsas de portales señalados por PolitiFact y Wikipedia, sobre política estadounidense e internacional entre 2015 y 2018. Las columnas son `title`, `text`, `subject` y `date`.

Tras eliminar duplicados, registros no informativos y **fugas de información** (las columnas `subject` y `date`, más más de 20 marcas de fuente dentro del texto, permitían acertar el 99,85 % sin leer la noticia), el dataset final tiene **38 401 noticias** (54,1 % reales y 45,9 % falsas). Detalle en [`data/LEEME.md`](data/LEEME.md).

## Estructura

```
data/
  Fake.csv, True.csv                 dataset original (Kaggle)
  fake_news_preprocesado.csv.gz      dataset final limpio
  particion_ids.csv                  partición 70/15/15 compartida
code/
  01_EDA_y_Preprocesamiento.ipynb            carga, EDA, auditoría de fuga, limpieza y normalización NLP
  02_Modelizacion_W2V_XGBoost_SVM.ipynb      Word2Vec + búsqueda de hiperparámetros de XGBoost y SVM
  03_Modelizacion_DistilBERT_Colab.ipynb     ajuste fino de DistilBERT (Google Colab, GPU T4)
  04_Comparacion_Final_McNemar_y_3_Niveles.ipynb  tabla comparativa, McNemar, error por sección, 3 niveles
  05_Polaridad_Emocional_NRC.ipynb           emociones con el léxico NRC y predicción de veracidad
  app/                                       interfaz gráfica en Streamlit para el usuario final
  resultados/                                tablas (CSV) y figuras
  requirements.txt
```

Orden de ejecución: 01 → 02 → 03 (en Colab; copiar `predicciones_test_bert.csv` y `resultados_test_bert.csv` a `code/resultados/`) → 04 → 05.

## Interfaz gráfica

App en Streamlit para que un usuario pegue una noticia y vea su nivel de veracidad, su emoción dominante y las palabras que más pesaron. Para ejecutarla: `cd code/app && streamlit run app.py` (detalle en [`code/app/LEEME.md`](code/app/LEEME.md)).

![GUI](docs/gui_ejemplo.png)

## Resultados

| Modelo (test, n = 5 761) | Accuracy | F1-macro | Recall Fake | ROC-AUC | Falsas clasificadas como reales |
| --- | --- | --- | --- | --- | --- |
| **DistilBERT (fine-tuning)** | **0.9951** | **0.9951** | **0.9958** | **0.9999** | **11** |
| TF-IDF + LinearSVC | 0.9821 | 0.9820 | 0.9728 | 0.9976 | 72 |
| Word2Vec + SVM (RBF) | 0.9703 | 0.9701 | 0.9592 | 0.9947 | 108 |
| Word2Vec + XGBoost | 0.9667 | 0.9664 | 0.9543 | 0.9947 | 121 |

La prueba exacta de McNemar confirma que DistilBERT supera a cada alternativa (p < 0,0001) y que TF-IDF supera a los modelos con Word2Vec.

## Conclusiones

- La auditoría de fuga fue decisiva. Sin ella, cualquier modelo habría aprendido a reconocer la fuente en lugar del lenguaje. Tras la limpieza, un modelo que no lee el contenido baja de 99,85 % a 56,81 % de accuracy.
- **DistilBERT** fue el modelo elegido a partir del EDA, porque puede distinguir por contexto noticias del mismo tema político. Los resultados confirmaron esa elección: 0,9951 de accuracy y solo 11 noticias falsas clasificadas como reales.
- **TF-IDF + SVM lineal** es la alternativa eficiente e interpretable: entrena en menos de un segundo en CPU y supera a los embeddings Word2Vec promediados, que diluyen la señal léxica.
- **P2:** solo el 0,21 % de las noticias queda como *dudosa*. Los niveles automáticos (*confiable* y *bulo*) tienen un 0,43 % de error.
- **P3:** las noticias falsas tienen más densidad de enojo, asco y negatividad, y las reales más "confianza". La asociación con la veracidad es significativa pero débil (V de Cramér 0,07). Solo con las emociones se alcanza una AUC de 0,75.
- **Limitación:** el corpus distingue sobre todo el estilo de Reuters frente al de portales específicos de 2015 a 2018. Con otras fuentes, idiomas o plataformas, el desempeño probablemente sería menor.
- **Trabajo futuro:** validar con corpus externos (LIAR, FakeNewsNet), usar modelos de emoción supervisados, predecir la viralidad con datos de interacción y aplicar Explainable AI en una interfaz para el usuario final.

## Licencia

[MIT](LICENSE). El dataset conserva la licencia y las condiciones de uso de su fuente original en Kaggle.
