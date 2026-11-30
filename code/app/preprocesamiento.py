"""Preprocesamiento de una noticia nueva, idéntico al del notebook 01 (secciones 3.2.3 y 3.2.5).

Produce `texto_clasico` (para TF-IDF) y `texto_transformer` (para DistilBERT) a partir de un titular y un cuerpo.
"""
import re
import unicodedata

# ---------- 3.2.3 Normalización de caracteres, apóstrofes y siglas ----------
EQUIVALENCIAS = {
    '’': "'", '‘': "'", '‛': "'", '′': "'", '´': "'", '`': "'",
    '“': '"', '”': '"', '„': '"', '″': '"',
    '–': '-', '—': '-', '−': '-', '‒': '-',
    '…': '...',
    '​': '', '‎': '', '‏': '', '\xad': '', '﻿': '',
}
TABLA_EQUIVALENCIAS = str.maketrans(EQUIVALENCIAS)


def quitar_tildes(texto):
    descompuesto = unicodedata.normalize('NFKD', texto)
    return ''.join(c for c in descompuesto if not unicodedata.combining(c))


def mismo_formato(original, reemplazo):
    return reemplazo.upper() if original.isupper() else reemplazo


REPARAR_APOSTROFES = [
    (r"\b((?:do|does|did|is|was|are|were|could|would|should|has|have|had|"
     r"must|need|might|ca|wo|ai|sha)n) (t)\b", r"\1'\2"),
    (r"\b(I) (m)\b", r"\1'\2"),
    (r"\b(you|we|they|who|what) (re)\b", r"\1'\2"),
    (r"\b(I|you|we|they|who|would|could|should|might|must) (ve)\b", r"\1'\2"),
    (r"\b(I|you|he|she|it|we|they|that|there|who) (ll|d)\b", r"\1'\2"),
    (r"\b([A-Za-z]+) (s)\b", r"\1'\2"),
]
REPARAR_APOSTROFES = [(re.compile(p, re.I), r) for p, r in REPARAR_APOSTROFES]

EXPANDIR_CONTRACCIONES = [
    (r"\b(can)'t\b", lambda m: m.group(1) + mismo_formato(m.group(0), ' not')),
    (r"\bwon't\b", lambda m: mismo_formato(m.group(0), 'will not')),
    (r"\bain't\b", lambda m: mismo_formato(m.group(0), 'is not')),
    (r"\bshan't\b", lambda m: mismo_formato(m.group(0), 'shall not')),
    (r"\b(\w+)n't\b", lambda m: m.group(1) + mismo_formato(m.group(0), ' not')),
    (r"\b(I)'m\b", lambda m: m.group(1) + mismo_formato(m.group(0), ' am')),
    (r"\b(\w+)'re\b", lambda m: m.group(1) + mismo_formato(m.group(0), ' are')),
    (r"\b(\w+)'ve\b", lambda m: m.group(1) + mismo_formato(m.group(0), ' have')),
    (r"\b(\w+)'ll\b", lambda m: m.group(1) + mismo_formato(m.group(0), ' will')),
    (r"\blet's\b", lambda m: mismo_formato(m.group(0), 'let us')),
]
EXPANDIR_CONTRACCIONES = [(re.compile(p, re.I), r) for p, r in EXPANDIR_CONTRACCIONES]


def us_a_usa(match):
    texto = match.string
    antes = texto[max(0, match.start() - 25):match.start()].split()
    despues = texto[match.end():match.end() + 25].split()
    vecinas = ([antes[-1]] if antes else []) + ([despues[0]] if despues else [])
    en_mayusculas = any(re.sub(r'\W', '', v).isupper() and len(re.sub(r'\W', '', v)) > 1 for v in vecinas)
    return match.group(0) if en_mayusculas else 'USA'


def normalizar_siglas(texto):
    texto = re.sub(r'\bU\.S\.A\.?', 'USA', texto)
    texto = re.sub(r'\bU\.S\.?(?![A-Za-z])', 'USA', texto)
    texto = re.sub(r'\b((?:[A-Z]\.){2,})', lambda m: m.group(1).replace('.', ''), texto)
    texto = re.sub(r'\bUS\b', us_a_usa, texto)
    return texto


def quitar_marcas_de_fuente(texto):
    """Versión reducida de la limpieza 3.2.2: quita las marcas de agencia/plataforma más comunes."""
    texto = re.sub(r'^.{0,80}?\(Reuters\)\s*-\s*', '', texto)                 # "WASHINGTON (Reuters) - "
    texto = re.sub(r'\((?:VIDEO|VIDEOS|IMAGES?|TWEETS?|AUDIO|DETAILS)\)', ' ', texto, flags=re.I)
    texto = re.sub(r'Featured image (?:via|by)[^.\n]*\.?', ' ', texto, flags=re.I)
    texto = re.sub(r'https?://\S+|pic\.twitter\.com/\S+', ' ', texto)
    return texto


def normalizar_texto(texto):
    texto = unicodedata.normalize('NFKC', str(texto))
    texto = texto.translate(TABLA_EQUIVALENCIAS)
    texto = quitar_tildes(texto)
    texto = re.sub(r'[^\x00-\x7F]', ' ', texto)
    for patron, reemplazo in REPARAR_APOSTROFES:
        texto = patron.sub(reemplazo, texto)
    for patron, reemplazo in EXPANDIR_CONTRACCIONES:
        texto = patron.sub(reemplazo, texto)
    texto = normalizar_siglas(texto)
    texto = re.sub(r'\(\s*\)', ' ', texto)
    texto = re.sub(r'(^|\s)/(?=\w)', r'\1', texto)
    texto = re.sub(r'\s+([,.;:!?])', r'\1', texto)
    return re.sub(r'\s+', ' ', texto).strip()


# ---------- 3.2.5 Normalización lingüística clásica ----------
# Lista de stopwords en inglés de NLTK (incluida aquí para no depender de una descarga),
# sin las negaciones ni "won", igual que en el notebook 01.
_NLTK_STOPWORDS = """i me my myself we our ours ourselves you you're you've you'll you'd your yours yourself yourselves
he him his himself she she's her hers herself it it's its itself they them their theirs themselves what which who whom
this that that'll these those am is are was were be been being have has had having do does did doing a an the and but
if or because as until while of at by for with about against between into through during before after above below to
from up down in out on off over under again further then once here there when where why how all any both each few more
most other some such no nor not only own same so than too very s t can will just don don't should should've now d ll m
o re ve y ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn hasn't haven haven't isn isn't ma
mightn mightn't mustn mustn't needn needn't shan shan't shouldn shouldn't wasn wasn't weren weren't won won't wouldn
wouldn't""".split()
PALABRAS_A_CONSERVAR = {'no', 'not', 'nor', 'won'}
STOPWORDS = set(_NLTK_STOPWORDS) - PALABRAS_A_CONSERVAR

_nlp = None


def nlp():
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
        except OSError:
            spacy.cli.download('en_core_web_sm')
            _nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
    return _nlp


def preparar(titular, cuerpo):
    """Devuelve (texto_clasico, texto_transformer) para una noticia nueva."""
    titular = normalizar_texto(quitar_marcas_de_fuente(titular or ''))
    cuerpo = normalizar_texto(quitar_marcas_de_fuente(cuerpo or ''))
    texto_transformer = f"{titular}. {cuerpo}".strip('. ') if titular else cuerpo
    doc = nlp()(texto_transformer)
    lemas = [t.lemma_.lower() for t in doc if t.is_alpha and len(t) > 1 and t.lower_ not in STOPWORDS]
    return ' '.join(lemas), texto_transformer
