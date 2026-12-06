"""Compara modelos de tono en titulares en español sobre el MISMO conjunto de prueba.

Uso:
    python evaluar.py                    -> todos los modelos (Haiku solo si hay ANTHROPIC_API_KEY en .env)
    python evaluar.py --sin-haiku        -> sin llamar a la API
    python evaluar.py --sin-embeddings   -> sin sentence-transformers (si no se instala en tu Python)
Resultados: carpeta resultados/ y la sección de resultados del README.md se actualiza sola.
"""
import argparse
import itertools
import os
import re

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import confusion_matrix

import modelos_clasicos as mc
from datos import CLASES, cargar
from estadistica import bootstrap_ic, exactitud, f1_macro, mcnemar

load_dotenv()
OUT = "resultados"


def correr_modelos(train, dev, test, usar_haiku, usar_embeddings):
    res = {"Clase mayoritaria (referencia)": mc.clase_mayoritaria(train, dev, test)}
    print("· TF-IDF + regresión logística...")
    res["TF-IDF + regresión logística"] = mc.tfidf_logistica(train, dev, test)
    if usar_embeddings:
        try:
            print("· Embeddings + regresión logística (la 1.ª vez descarga el modelo)...")
            res["Embeddings + regresión logística"] = mc.embeddings_logistica(train, dev, test)
        except ImportError:
            print("  sentence-transformers no está instalado: se omite (usa --sin-embeddings para no ver esto).")
    if usar_haiku:
        if os.getenv("ANTHROPIC_API_KEY"):
            from modelo_haiku import clasificar
            print(f"· Claude Haiku zero-shot sobre {len(test)} titulares...")
            res["Claude Haiku (zero-shot)"] = clasificar(test)
        else:
            print("  No hay ANTHROPIC_API_KEY en .env: se omite Haiku.")
    return res


def tabla_metricas(y, res, n):
    filas = []
    for nombre, r in res.items():
        p = r["pred"]
        e_lo, e_hi = bootstrap_ic(y, p, exactitud)
        f_lo, f_hi = bootstrap_ic(y, p, f1_macro)
        filas.append({"modelo": nombre, "exactitud": exactitud(y, p), "exactitud_ic_bajo": e_lo,
                      "exactitud_ic_alto": e_hi, "f1_macro": f1_macro(y, p), "f1_ic_bajo": f_lo, "f1_ic_alto": f_hi,
                      "segundos": r["segundos"], "costo_usd": r["costo_usd"],
                      "costo_por_1000_usd": r["costo_usd"] / n * 1000, "detalle": r["detalle"]})
    return pd.DataFrame(filas)


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("  matplotlib no está instalado: se omiten las gráficas.")
        return None


def grafica_comparacion(met, archivo="comparacion_modelos.png",
                        titulo="Tono de titulares en español: ¿qué modelo clasifica mejor?"):
    plt = _plt()
    if plt is None:
        return None
    AZUL, GRIS, TXT = "#257de0", "#9aa3ad", "#191919"
    m = met.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(m) + 1.8), dpi=150)
    for i, (_, f) in enumerate(m.iterrows()):
        color = GRIS if "referencia" in f["modelo"] else AZUL
        ax.plot([f["f1_ic_bajo"], f["f1_ic_alto"]], [i, i], color=color, lw=3, alpha=.45, solid_capstyle="round")
        ax.plot(f["f1_macro"], i, "o", color=color, ms=9, mec="white", mew=2)
        ax.text(f["f1_ic_alto"] + 0.01, i, f"{f['f1_macro']:.2f}", va="center", fontsize=10, color=TXT,
                fontweight="bold")
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels(m["modelo"], fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 macro en el conjunto de prueba (punto) e intervalo de confianza 95 % (línea)", fontsize=9)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.xaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.set_title(titulo, loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/{archivo}")
    plt.close(fig)
    return archivo


def grafica_confusion(y, pred, nombre, archivo="matriz_confusion.png"):
    plt = _plt()
    if plt is None:
        return None
    cm = confusion_matrix(y, pred, labels=CLASES)
    fig, ax = plt.subplots(figsize=(5, 4.3), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "#191919")
    ax.set_xticks(range(3), CLASES)
    ax.set_yticks(range(3), CLASES)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión: {nombre}", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/{archivo}")
    plt.close(fig)
    return archivo


def graficas(y, res, met):
    mejor = met[~met["modelo"].str.contains("referencia")].sort_values("f1_macro").iloc[-1]["modelo"]
    return [a for a in (grafica_comparacion(met), grafica_confusion(y, res[mejor]["pred"], mejor)) if a]


def formato_p(p):
    return "p < 0,0001" if p < 0.0001 else f"p = {p:.4f}".replace(".", ",")


def actualizar_readme(met, comp, n, imagenes):
    def pct(x):
        return f"{x:.1%}".replace(".", ",")
    filas = ["| Modelo | Exactitud (IC 95 %) | F1 macro (IC 95 %) | Costo por 1.000 titulares |",
             "|---|---|---|---|"]
    for _, f in met.iterrows():
        costo = "0 USD" if f["costo_usd"] == 0 else f"{f['costo_por_1000_usd']:.3f} USD".replace(".", ",")
        f1 = f"{f['f1_macro']:.3f} ({f['f1_ic_bajo']:.3f}–{f['f1_ic_alto']:.3f})".replace(".", ",")
        filas.append(f"| {f['modelo']} | {pct(f['exactitud'])} ({pct(f['exactitud_ic_bajo'])}–"
                     f"{pct(f['exactitud_ic_alto'])}) | {f1} | {costo} |")
    lineas = [f"Conjunto de prueba: **{n} titulares** que ningún modelo vio al entrenar ni al elegir parámetros.", "",
              *filas, "", "**Prueba de McNemar** (H0: los dos modelos se equivocan igual de seguido):", ""]
    for _, c in comp.iterrows():
        veredicto = "diferencia significativa" if c["p_valor"] < 0.05 else "sin diferencia significativa"
        lineas.append(f"- {c['modelo_a']} vs. {c['modelo_b']}: solo acierta el primero en {c['solo_a_acierta']} "
                      f"titulares y solo el segundo en {c['solo_b_acierta']}; {formato_p(c['p_valor'])} → **{veredicto}** "
                      f"(α = 0,05).")
    for img in imagenes:
        lineas += ["", f"![{img}](resultados/{img})"]
    bloque = "\n".join(lineas)
    if not os.path.exists("README.md"):
        return
    txt = open("README.md", encoding="utf-8").read()
    nuevo = re.sub(r"(<!-- RESULTADOS_INICIO -->).*?(<!-- RESULTADOS_FIN -->)",
                   lambda m: f"{m.group(1)}\n{bloque}\n{m.group(2)}", txt, flags=re.S)
    open("README.md", "w", encoding="utf-8").write(nuevo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-haiku", action="store_true")
    ap.add_argument("--sin-embeddings", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    partes = cargar()
    train, dev, test = partes["train"], partes["dev"], partes["test"]
    print(f"Datos: train {len(train)} | dev {len(dev)} | test {len(test)}")

    res = correr_modelos(train, dev, test, not args.sin_haiku, not args.sin_embeddings)
    y = test["etiqueta"].tolist()
    met = tabla_metricas(y, res, len(test))

    reales = [k for k in res if "referencia" not in k]
    comp = pd.DataFrame([{"modelo_a": a, "modelo_b": b, **mcnemar(y, res[a]["pred"], res[b]["pred"])}
                         for a, b in itertools.combinations(reales, 2)])
    if comp.empty:
        comp = pd.DataFrame(columns=["modelo_a", "modelo_b", "solo_a_acierta", "solo_b_acierta", "p_valor"])

    pred = test[["titulo", "target", "etiqueta"]].copy()
    for k, r in res.items():
        pred[k] = list(r["pred"])
    pred.to_csv(f"{OUT}/predicciones.csv", index=False, encoding="utf-8-sig")
    met.to_csv(f"{OUT}/metricas.csv", index=False, encoding="utf-8-sig")
    comp.to_csv(f"{OUT}/mcnemar.csv", index=False, encoding="utf-8-sig")

    imagenes = graficas(y, res, met)
    actualizar_readme(met, comp, len(test), imagenes)

    print("\n================ RESULTADOS (conjunto de prueba) ================")
    for _, f in met.iterrows():
        print(f"{f['modelo']:<36} exactitud {f['exactitud']:.1%} [{f['exactitud_ic_bajo']:.1%}-"
              f"{f['exactitud_ic_alto']:.1%}]  F1 macro {f['f1_macro']:.3f}  costo {f['costo_usd']:.4f} USD")
    print("\nMcNemar:")
    for _, c in comp.iterrows():
        print(f"  {c['modelo_a']} vs {c['modelo_b']}: {formato_p(c['p_valor'])}")
    print(f"\nArchivos en {OUT}/ y README.md actualizado.")


if __name__ == "__main__":
    main()
