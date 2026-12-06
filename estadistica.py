"""Intervalos de confianza por bootstrap y prueba de McNemar para comparar dos modelos."""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


def bootstrap_ic(y, pred, metrica, n=2000, semilla=42, nivel=0.95):
    """Remuestrea el conjunto de prueba con reemplazo para estimar la incertidumbre de la métrica."""
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    valores = np.array([metrica(y[i], pred[i]) for i in idx])
    a = (1 - nivel) / 2
    return float(np.quantile(valores, a)), float(np.quantile(valores, 1 - a))


def exactitud(y, p):
    return accuracy_score(y, p)


def f1_macro(y, p):
    return f1_score(y, p, average="macro", labels=["negativo", "neutral", "positivo"], zero_division=0)


def mcnemar(y, pred_a, pred_b):
    """H0: los dos modelos se equivocan con la misma frecuencia.
    Solo cuentan los titulares donde uno acierta y el otro no (b y c). Prueba binomial exacta."""
    y, a, b_ = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    acierta_a, acierta_b = a == y, b_ == y
    b = int(np.sum(acierta_a & ~acierta_b))
    c = int(np.sum(~acierta_a & acierta_b))
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"solo_a_acierta": b, "solo_b_acierta": c, "p_valor": float(p)}
