"""Entrena el modelo TF-IDF + LinearSVC calibrado que usa la app y lo guarda en modelo_tfidf.joblib.

Usa la misma partición que el informe (data/particion_ids.csv) y los mismos hiperparámetros.
La calibración (sigmoide, validación cruzada de 3 pliegues) convierte el margen del SVM en una
probabilidad, necesaria para los tres niveles de veracidad.
Ejecutar desde code/app:  python entrenar_modelo.py
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

DATA = '../../data/fake_news_preprocesado.csv'
if not os.path.exists(DATA):
    DATA += '.gz'
df = pd.read_csv(DATA, usecols=['id_noticia', 'texto_clasico', 'label']).merge(
    pd.read_csv('../../data/particion_ids.csv'), on='id_noticia')
tr, te = df[df.split == 'train'], df[df.split == 'test']

tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
Xtr = tfidf.fit_transform(tr.texto_clasico)
svm = LinearSVC(C=1.0, random_state=42).fit(Xtr, tr.label)                       # para explicar (coeficientes)
cal = CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), method='sigmoid', cv=3).fit(Xtr, tr.label)

Xte = tfidf.transform(te.texto_clasico)
p = cal.predict_proba(Xte)[:, 1]
print(f'Test: accuracy {accuracy_score(te.label, p >= .5):.4f} | F1-macro {f1_score(te.label, p >= .5, average="macro"):.4f}')
niv = np.where(p >= .8, 'Confiable', np.where(p <= .2, 'Bulo', 'Dudosa'))
print(pd.crosstab(niv, te.label.map({0: 'Fake', 1: 'Real'})))

joblib.dump({'tfidf': tfidf, 'svm': svm, 'calibrado': cal}, 'modelo_tfidf.joblib', compress=3)
print('Guardado modelo_tfidf.joblib')
