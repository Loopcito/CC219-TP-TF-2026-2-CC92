# Interfaz gráfica (Streamlit)

App para el usuario final: pega el titular y el cuerpo de una noticia en inglés y obtén
el nivel de veracidad (confiable, dudosa o bulo), la emoción dominante, el perfil emocional
y las palabras que más pesaron en la decisión.

```bash
cd code/app
pip install -r requirements_app.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

- `modelo_tfidf.joblib` ya viene entrenado (TF-IDF + LinearSVC calibrado; accuracy 0,982 en test). Para regenerarlo: `python entrenar_modelo.py`.
- **DistilBERT (opcional):** copia la carpeta `modelo_distilbert/` que genera el notebook 03 dentro de `code/app/` e instala `torch` y `transformers`. La app la detecta y ofrece ese modelo en la barra lateral.
- `preprocesamiento.py` replica la normalización y lematización del notebook 01, para que el texto nuevo llegue al modelo igual que los datos de entrenamiento.

![Ejemplo](../../docs/gui_ejemplo.png)
