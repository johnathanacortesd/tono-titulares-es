"""Carga del conjunto de titulares con tono hacia una entidad (pysentimiento, Hugging Face).

Cada fila: un titular, la entidad evaluada y el tono hacia ella (negativo, neutral, positivo).
Si existe datos/titulares.parquet (columnas: split, titulo, target, etiqueta) se usa ese archivo;
sirve para trabajar sin internet o con tus propios datos públicos.
"""
import os

import pandas as pd

DATASET = "pysentimiento/spanish-targeted-sentiment-headlines"
ARCHIVO_LOCAL = os.path.join("datos", "titulares.parquet")
CLASES = ["negativo", "neutral", "positivo"]
# El dataset trae las etiquetas como 0, 1, 2 (0NEG, 1NEU, 2POS en su descripción)
MAPA = {"0NEG": "negativo", "1NEU": "neutral", "2POS": "positivo",
        "NEG": "negativo", "NEU": "neutral", "POS": "positivo",
        "0": "negativo", "1": "neutral", "2": "positivo"}


def _normalizar(valor, nombres=None) -> str:
    if nombres is not None and not isinstance(valor, str):
        valor = nombres[int(valor)]
    return MAPA.get(str(valor).upper(), str(valor).lower())


def cargar() -> dict[str, pd.DataFrame]:
    """Devuelve {'train': df, 'dev': df, 'test': df} con columnas titulo, target, etiqueta, texto."""
    if os.path.exists(ARCHIVO_LOCAL):
        df = pd.read_parquet(ARCHIVO_LOCAL)
        partes = {s: g.drop(columns="split").reset_index(drop=True) for s, g in df.groupby("split")}
    else:
        from datasets import load_dataset
        ds = load_dataset(DATASET)
        partes = {}
        for split in ds:
            nombres = getattr(ds[split].features["label"], "names", None)
            d = ds[split].to_pandas()
            d["etiqueta"] = [_normalizar(v, nombres) for v in d["label"]]
            partes[split] = d[["titulo", "target", "etiqueta"]].reset_index(drop=True)
        os.makedirs("datos", exist_ok=True)
        pd.concat([p.assign(split=s) for s, p in partes.items()]).to_parquet(ARCHIVO_LOCAL, index=False)

    if "validation" in partes and "dev" not in partes:
        partes["dev"] = partes.pop("validation")
    for d in partes.values():
        d["etiqueta"] = [_normalizar(v) for v in d["etiqueta"]]
        # El tono es HACIA la entidad: el modelo necesita saber cuál es
        d["texto"] = "Entidad: " + d["target"].astype(str) + " | Titular: " + d["titulo"].astype(str)
        desconocidas = set(d["etiqueta"]) - set(CLASES)
        if desconocidas:
            raise ValueError(f"Etiquetas inesperadas: {desconocidas}")
    return partes


if __name__ == "__main__":
    p = cargar()
    for s, d in p.items():
        print(f"{s:5s} {len(d):5d} filas | " + " ".join(f"{c}: {(d['etiqueta'] == c).mean():.0%}" for c in CLASES))
    print("\nEjemplo:", p["train"]["texto"].iloc[0], "->", p["train"]["etiqueta"].iloc[0])
