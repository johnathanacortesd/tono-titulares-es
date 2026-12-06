"""Modelos con scikit-learn. El hiperparámetro C se elige SOLO con el conjunto de validación (dev);
después se reentrena con train + dev y se evalúa una única vez en test."""
import time

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

VALORES_C = [0.1, 0.3, 1, 3, 10, 30]


def _elegir_c(construir, x_tr, y_tr, x_dev, y_dev):
    puntajes = {}
    for c in VALORES_C:
        m = construir(c).fit(x_tr, y_tr)
        puntajes[c] = f1_score(y_dev, m.predict(x_dev), average="macro")
    return max(puntajes, key=puntajes.get), puntajes


def clase_mayoritaria(train, dev, test):
    m = DummyClassifier(strategy="most_frequent").fit(train["texto"], train["etiqueta"])
    return {"pred": m.predict(test["texto"]), "detalle": f"siempre '{m.classes_[np.argmax(m.class_prior_)]}'",
            "segundos": 0.0, "costo_usd": 0.0}


def tfidf_logistica(train, dev, test):
    def construir(c):
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                             LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))
    c, _ = _elegir_c(construir, train["texto"], train["etiqueta"], dev["texto"], dev["etiqueta"])
    t0 = time.perf_counter()
    m = construir(c).fit(list(train["texto"]) + list(dev["texto"]), list(train["etiqueta"]) + list(dev["etiqueta"]))
    pred = m.predict(test["texto"])
    return {"pred": pred, "detalle": f"C={c} elegido en dev", "segundos": time.perf_counter() - t0, "costo_usd": 0.0}


def embeddings_logistica(train, dev, test, modelo="paraphrase-multilingual-MiniLM-L12-v2"):
    from sentence_transformers import SentenceTransformer  # opcional y pesado (descarga ~470 MB la 1.ª vez)
    t0 = time.perf_counter()
    st = SentenceTransformer(modelo)
    e_tr, e_dev, e_te = (st.encode(list(d["texto"]), batch_size=64, show_progress_bar=False,
                                   normalize_embeddings=True) for d in (train, dev, test))

    def construir(c):
        return LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
    c, _ = _elegir_c(construir, e_tr, train["etiqueta"], e_dev, dev["etiqueta"])
    m = construir(c).fit(np.vstack([e_tr, e_dev]), list(train["etiqueta"]) + list(dev["etiqueta"]))
    return {"pred": m.predict(e_te), "detalle": f"{modelo}, C={c} elegido en dev",
            "segundos": time.perf_counter() - t0, "costo_usd": 0.0}
