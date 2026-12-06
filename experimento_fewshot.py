"""Experimento 2: ¿mejora Haiku si le damos ejemplos?

1. Prueba 1, 3 y 5 ejemplos por tono sobre el conjunto de VALIDACIÓN.
2. Elige la versión con mejor F1 macro en validación.
3. Corre SOLO esa versión una vez sobre el conjunto de PRUEBA y la compara con los modelos del experimento 1.

Antes hay que haber corrido `python evaluar.py` (usa resultados/predicciones.csv).
Uso:  python experimento_fewshot.py            (5 llamadas en paralelo)
      python experimento_fewshot.py --hilos 3  (más lento, si tu cuenta tiene límites bajos)
"""
import argparse
import os
import re

import pandas as pd
from dotenv import load_dotenv

import fewshot
from datos import cargar
from estadistica import bootstrap_ic, f1_macro, mcnemar
from evaluar import OUT, formato_p, grafica_comparacion, tabla_metricas

load_dotenv()
VARIANTES = [1, 3, 5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hilos", type=int, default=5)
    args = ap.parse_args()

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("No hay ANTHROPIC_API_KEY en .env")
    ruta_pred = os.path.join(OUT, "predicciones.csv")
    if not os.path.exists(ruta_pred):
        raise SystemExit("Primero corre: python evaluar.py")

    partes = cargar()
    train, dev, test = partes["train"], partes["dev"], partes["test"]

    print(f"Paso 1: elegir la versión en validación ({len(dev)} titulares por versión, {args.hilos} en paralelo)")
    filas_dev, costo_total = [], 0.0
    for k in VARIANTES:
        print(f"  · {k} ejemplo(s) por tono")
        r = fewshot.clasificar(dev, k, train, hilos=args.hilos)
        f1 = f1_macro(dev["etiqueta"].tolist(), r["pred"])
        lo, hi = bootstrap_ic(dev["etiqueta"].tolist(), r["pred"], f1_macro)
        costo_total += r["costo_usd"]
        filas_dev.append({"ejemplos_por_tono": k, "f1_macro_validacion": f1, "ic_bajo": lo, "ic_alto": hi,
                          "costo_usd": r["costo_usd"]})
        print(f"    F1 macro en validación: {f1:.3f} [{lo:.3f}-{hi:.3f}]  costo {r['costo_usd']:.4f} USD")
    val = pd.DataFrame(filas_dev)
    val.to_csv(os.path.join(OUT, "fewshot_validacion.csv"), index=False, encoding="utf-8-sig")
    mejor_k = int(val.sort_values("f1_macro_validacion").iloc[-1]["ejemplos_por_tono"])

    print(f"\nPaso 2: la mejor versión ({mejor_k} por tono) se evalúa UNA vez en prueba ({len(test)} titulares)")
    r_test = fewshot.clasificar(test, mejor_k, train, hilos=args.hilos)
    costo_total += r_test["costo_usd"]
    nombre_fs = f"Claude Haiku (few-shot, {3 * mejor_k} ejemplos)"

    pred = pd.read_csv(ruta_pred)
    pred[nombre_fs] = r_test["pred"]
    pred.to_csv(ruta_pred, index=False, encoding="utf-8-sig")
    y = pred["etiqueta"].tolist()

    modelos = [c for c in pred.columns if c not in ("titulo", "target", "etiqueta")]
    met_previas = pd.read_csv(os.path.join(OUT, "metricas.csv"))
    res = {}
    for m in modelos:
        previo = met_previas[met_previas["modelo"] == m]
        costo = float(previo["costo_usd"].iloc[0]) if len(previo) else r_test["costo_usd"]
        res[m] = {"pred": pred[m].tolist(), "segundos": 0.0, "costo_usd": costo, "detalle": ""}
    res[nombre_fs]["detalle"] = r_test["detalle"]
    met = tabla_metricas(y, res, len(test))
    met.to_csv(os.path.join(OUT, "metricas_con_fewshot.csv"), index=False, encoding="utf-8-sig")

    comparaciones = [m for m in modelos if m != nombre_fs and "referencia" not in m]
    comp = pd.DataFrame([{"modelo_a": nombre_fs, "modelo_b": m, **mcnemar(y, pred[nombre_fs], pred[m])}
                         for m in comparaciones])
    comp.to_csv(os.path.join(OUT, "mcnemar_fewshot.csv"), index=False, encoding="utf-8-sig")
    imagen = grafica_comparacion(met, "comparacion_con_fewshot.png",
                                 "¿Mejora Haiku con ejemplos? Comparación en el conjunto de prueba")

    # README
    def pct(x):
        return f"{x:.1%}".replace(".", ",")
    lin = ["Ejemplos elegidos al azar (semilla fija) del conjunto de entrenamiento, la misma cantidad por tono.", "",
           "**Paso 1, elección en validación** (el conjunto de prueba no se usa aquí):", "",
           "| Ejemplos por tono | F1 macro en validación (IC 95 %) |", "|---|---|"]
    for _, f in val.iterrows():
        marca = " ← elegida" if int(f["ejemplos_por_tono"]) == mejor_k else ""
        lin.append(f"| {int(f['ejemplos_por_tono'])} | {f['f1_macro_validacion']:.3f} ({f['ic_bajo']:.3f}–"
                   f"{f['ic_alto']:.3f}){marca} |".replace(".", ","))
    fila = met[met["modelo"] == nombre_fs].iloc[0]
    def dec(x, n=3):
        return f"{x:.{n}f}".replace(".", ",")
    lin += ["", f"**Paso 2, una sola evaluación en prueba:** {nombre_fs} logra exactitud {pct(fila['exactitud'])} "
                f"({pct(fila['exactitud_ic_bajo'])}–{pct(fila['exactitud_ic_alto'])}) y F1 macro "
                f"{dec(fila['f1_macro'])} ({dec(fila['f1_ic_bajo'])}–{dec(fila['f1_ic_alto'])}), con un costo de "
                f"{dec(fila['costo_por_1000_usd'])} USD por 1.000 titulares.", ""]
    for _, c in comp.iterrows():
        veredicto = "diferencia significativa" if c["p_valor"] < 0.05 else "sin diferencia significativa"
        lin.append(f"- Frente a {c['modelo_b']}: solo acierta el few-shot en {c['solo_a_acierta']} titulares y solo "
                   f"el otro en {c['solo_b_acierta']}; {formato_p(c['p_valor'])} → **{veredicto}**.")
    lin += ["", f"Costo total del experimento (validación + prueba): {dec(costo_total)} USD."]
    if imagen:
        lin += ["", f"![{imagen}](resultados/{imagen})"]
    if os.path.exists("README.md"):
        txt = open("README.md", encoding="utf-8").read()
        txt = re.sub(r"(<!-- FEWSHOT_INICIO -->).*?(<!-- FEWSHOT_FIN -->)",
                     lambda m: f"{m.group(1)}\n" + "\n".join(lin) + f"\n{m.group(2)}", txt, flags=re.S)
        open("README.md", "w", encoding="utf-8").write(txt)

    print("\n================ RESULTADOS EN PRUEBA ================")
    for _, f in met.iterrows():
        print(f"{f['modelo']:<40} exactitud {f['exactitud']:.1%} [{f['exactitud_ic_bajo']:.1%}-"
              f"{f['exactitud_ic_alto']:.1%}]  F1 macro {f['f1_macro']:.3f}")
    print("\nMcNemar (few-shot frente a cada modelo):")
    for _, c in comp.iterrows():
        print(f"  vs {c['modelo_b']}: {formato_p(c['p_valor'])}")
    print(f"\nCosto total del experimento: {costo_total:.3f} USD. README.md actualizado.")


if __name__ == "__main__":
    main()
