"""Claude Haiku con ejemplos (few-shot), con varias llamadas en paralelo.

- Los ejemplos salen SOLO del conjunto de entrenamiento, al azar con semilla fija y la misma cantidad por tono.
- Caché en resultados/cache_fewshot.json: si se corta, retoma sin pagar dos veces.
- El cliente reintenta solo cuando la API responde 429 (demasiadas solicitudes) o está saturada.
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from datos import CLASES
from modelo_haiku import INSTRUCCIONES, PRECIO_ENTRADA, PRECIO_SALIDA, _parsear

CACHE = os.path.join("resultados", "cache_fewshot.json")


def elegir_ejemplos(train, por_clase, semilla=42):
    partes = [train[train["etiqueta"] == c].sample(por_clase, random_state=semilla) for c in CLASES]
    import pandas as pd
    return pd.concat(partes).sample(frac=1, random_state=semilla)  # mezclados para no sugerir un orden


def instrucciones_con_ejemplos(ejemplos):
    lineas = [f"Entidad: {r.target}\nTitular: {r.titulo}\nTono: {r.etiqueta}" for r in ejemplos.itertuples()]
    return INSTRUCCIONES + "\n\nEjemplos ya clasificados:\n\n" + "\n\n".join(lineas)


def clasificar(df, por_clase, train, modelo="claude-haiku-5-5", hilos=5, cliente=None):
    import anthropic
    if cliente is None:
        cliente = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"), base_url="https://api.anthropic.com",
                                      max_retries=8)
    os.makedirs("resultados", exist_ok=True)
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    candado = threading.Lock()
    sistema = instrucciones_con_ejemplos(elegir_ejemplos(train, por_clase))
    filas = list(zip(df["titulo"], df["target"]))
    claves = [f"{modelo}||k{por_clase}||{t}||{x}" for x, t in filas]
    pendientes = [(c, x, t) for c, (x, t) in zip(claves, filas) if c not in cache]
    hechas = [0]

    def una(clave, titulo, target):
        msg = cliente.messages.create(model=modelo, max_tokens=1024, system=sistema,
                                      messages=[{"role": "user", "content": f"Entidad: {target}\nTitular: {titulo}"}])
        texto = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        with candado:
            cache[clave] = {"respuesta": texto, "in": msg.usage.input_tokens, "out": msg.usage.output_tokens}
            hechas[0] += 1
            if hechas[0] % 50 == 0 or hechas[0] == len(pendientes):
                json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"    {hechas[0]}/{len(pendientes)} titulares")

    t0 = time.perf_counter()
    if pendientes:
        with ThreadPoolExecutor(max_workers=hilos) as ex:
            futuros = [ex.submit(una, *p) for p in pendientes]
            for f in as_completed(futuros):
                f.result()  # si una llamada falla tras los reintentos, se ve el error
        json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)

    preds = [_parsear(cache[c]["respuesta"]) for c in claves]
    tok_in = sum(cache[c]["in"] for c in claves)
    tok_out = sum(cache[c]["out"] for c in claves)
    costo = tok_in * PRECIO_ENTRADA + tok_out * PRECIO_SALIDA
    return {"pred": preds, "segundos": time.perf_counter() - t0, "costo_usd": costo,
            "detalle": f"{modelo}, {por_clase} ejemplos por tono ({3 * por_clase} en total), "
                       f"{tok_in:,} tokens de entrada y {tok_out:,} de salida"}
