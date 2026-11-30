"""Analizador de veracidad y tono emocional de noticias (GUI para el usuario final).

Ejecutar desde code/app:   streamlit run app.py
- Modelo por defecto: TF-IDF + LinearSVC calibrado (modelo_tfidf.joblib, corre en cualquier CPU).
- Opcional: si existe la carpeta modelo_distilbert/ (salida del notebook 03), se ofrece DistilBERT.
"""
import json
import os
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocesamiento import preparar

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA_BERT = os.path.join(AQUI, 'modelo_distilbert')
NIVELES = {
    'Confiable': ('🟢', '#15803D', 'El texto se parece al estilo de las noticias verificadas del corpus.'),
    'Dudosa': ('🟡', '#B45309', 'El modelo no está seguro. Conviene verificarla en fuentes oficiales.'),
    'Bulo': ('🔴', '#B91C1C', 'El texto se parece al estilo de las noticias falsas del corpus.'),
}
EMO_ES = {'anger': 'Enojo', 'fear': 'Miedo', 'joy': 'Alegría', 'surprise': 'Sorpresa', 'sadness': 'Tristeza',
          'disgust': 'Asco', 'trust': 'Confianza', 'anticipation': 'Anticipación', 'neutral': 'Neutral'}
DOMINIO = {'trump', 'vote', 'white', 'government', 'court', 'deal', 'watch', 'president', 'house', 'case', 'rule',
           'change', 'force', 'money', 'organization', 'intelligence', 'majority', 'military', 'police', 'defense',
           'opposition', 'supporter', 'senate', 'congress', 'election', 'party', 'republican', 'democrat', 'official',
           'minister', 'state', 'law', 'policy', 'tax', 'pay', 'elect'}


@st.cache_resource
def cargar_tfidf():
    return joblib.load(os.path.join(AQUI, 'modelo_tfidf.joblib'))


@st.cache_resource
def cargar_lexico():
    import nrclex
    ruta = os.path.join(os.path.dirname(nrclex.__file__), 'data', 'nrc_en.json')
    lex = json.load(open(ruta, encoding='utf-8'))
    return {k: v for k, v in lex.items() if k not in DOMINIO}


@st.cache_resource
def cargar_bert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(RUTA_BERT)
    mod = AutoModelForSequenceClassification.from_pretrained(RUTA_BERT).eval()
    return tok, mod


def nivel(p):
    return 'Confiable' if p >= 0.8 else ('Bulo' if p <= 0.2 else 'Dudosa')


def prob_tfidf(texto_clasico):
    m = cargar_tfidf()
    X = m['tfidf'].transform([texto_clasico])
    p = float(m['calibrado'].predict_proba(X)[0, 1])
    # Explicación: aporte de cada término = peso TF-IDF en la noticia × coeficiente del SVM
    nombres = m['tfidf'].get_feature_names_out()
    fila = X.tocoo()
    aportes = pd.DataFrame({'término': nombres[fila.col], 'aporte': fila.data * m['svm'].coef_[0][fila.col]})
    return p, aportes.sort_values('aporte')


def prob_bert(texto_transformer):
    import torch
    tok, mod = cargar_bert()
    enc = tok(texto_transformer, truncation=True, max_length=512, return_tensors='pt')
    with torch.no_grad():
        return float(torch.softmax(mod(**enc).logits, -1)[0, 1])


def emociones(texto_clasico):
    lex = cargar_lexico()
    w = texto_clasico.split()
    c = Counter(e for x in w for e in lex.get(x, ()))
    n = max(len(w), 1)
    dens = {e: c[e] / n for e in ['anger', 'fear', 'joy', 'surprise', 'sadness', 'disgust', 'trust', 'anticipation']}
    b4 = sorted(['anger', 'fear', 'joy', 'surprise'], key=lambda e: dens[e], reverse=True)
    dom = b4[0] if dens[b4[0]] >= 0.01 and dens[b4[0]] >= 1.2 * dens[b4[1]] else 'neutral'
    return dom, dens


# ---------------------------- Interfaz ----------------------------
st.set_page_config(page_title='Analizador de noticias', page_icon='📰', layout='centered')
st.title('📰 Analizador de veracidad y tono emocional')
st.caption('Trabajo final CC219 · Aplicaciones de Data Science · Belledonne – Orihuela')

with st.sidebar:
    st.header('Modelo')
    opciones = ['TF-IDF + SVM lineal (rápido)']
    if os.path.isdir(RUTA_BERT):
        opciones.append('DistilBERT (más preciso)')
    modelo = st.radio('Clasificador de veracidad', opciones)
    if len(opciones) == 1:
        st.info('Para usar DistilBERT, copia la carpeta `modelo_distilbert/` del notebook 03 dentro de `code/app/`.')
    st.markdown('**Niveles**: Confiable si p ≥ 0,8 · Bulo si p ≤ 0,2 · Dudosa en medio.')
    st.warning('Entrenado con noticias en inglés de Reuters y portales señalados (2015–2018). '
               'Mide el estilo del texto, no verifica los hechos.')

titular = st.text_input('Titular (en inglés)')
cuerpo = st.text_area('Cuerpo de la noticia (en inglés)', height=220)

if st.button('Analizar', type='primary', disabled=not (titular or cuerpo).strip()):
    with st.spinner('Procesando…'):
        clasico, transformer = preparar(titular, cuerpo)
        if not clasico:
            st.error('No quedaron palabras útiles tras el preprocesamiento. Escribe un texto más largo.')
            st.stop()
        p_tf, aportes = prob_tfidf(clasico)
        p = prob_bert(transformer) if modelo.startswith('DistilBERT') else p_tf
        niv = nivel(p)
        dom, dens = emociones(clasico)

    icono, color, desc = NIVELES[niv]
    st.markdown(f"<div style='padding:1rem;border-radius:12px;background:{color}15;border:1px solid {color}55'>"
                f"<span style='font-size:1.6rem;font-weight:700;color:{color}'>{icono} {niv}</span><br>"
                f"<span>{desc}</span></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric('Probabilidad de ser real', f'{p:.1%}')
    c2.metric('Emoción dominante', EMO_ES[dom])
    c3.metric('Palabras analizadas', len(clasico.split()))
    st.progress(p)

    st.subheader('¿Qué palabras pesaron más?')
    st.caption('Aporte de cada término según el modelo TF-IDF (negativo empuja a "falsa", positivo a "real").')
    col_f, col_r = st.columns(2)
    col_f.markdown('**Hacia falsa**')
    col_f.dataframe(aportes.head(8).assign(aporte=lambda d: d.aporte.round(3)), hide_index=True, width='stretch')
    col_r.markdown('**Hacia real**')
    col_r.dataframe(aportes.tail(8).iloc[::-1].assign(aporte=lambda d: d.aporte.round(3)), hide_index=True, width='stretch')

    st.subheader('Perfil emocional (léxico NRC)')
    st.bar_chart(pd.Series({EMO_ES[k]: v * 100 for k, v in dens.items()}, name='% de palabras'), horizontal=True)
    with st.expander('Texto preprocesado'):
        st.write(clasico)
