"""Clasificación zero-shot con Claude Haiku (sin entrenamiento, sin ver ejemplos etiquetados).

- Guarda cada respuesta en resultados/cache_haiku.json: si lo vuelves a correr no se paga dos veces.
- Calcula el costo real con los tokens que reporta la API.
"""
import json
import os
import time

PRECIO_ENTRADA = 0.10 / 1_000_000   # USD por token, Claude Haiku 5.5 (verifica en la página de precios)
PRECIO_SALIDA = 0.50 / 1_000_000
CACHE = os.path.join("resultados", "cache_haiku.json")

INSTRUCCIONES = (
    "Eres un analista de medios. Clasifica el tono del titular HACIA la entidad indicada, no el tono general "
    "de la noticia.\n"
    "- negativo: el titular perjudica, critica o deja mal parada a la entidad.\n"
    "- positivo: la favorece o la deja bien parada.\n"
    "- neutral: la menciona de forma informativa, sin juicio claro.\n"
    "Responde solo con una palabra: negativo, neutral o positivo."
)


def _parsear(texto: str) -> str:
    t = texto.strip().lower()
    for clase in ("negativo", "positivo", "neutral"):
        if clase in t:
            return clase
    return "sin_respuesta"


def clasificar(test, modelo="claude-haiku-5-5", cliente=None, pausa=0.0):
    import anthropic
    if cliente is None:
        # base_url fija: evita que una variable ANTHROPIC_BASE_URL desvíe la clave a otro servidor
        cliente = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"), base_url="https://api.anthropic.com")
    os.makedirs("resultados", exist_ok=True)
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}

    preds, tok_in, tok_out, nuevas = [], 0, 0, 0
    t0 = time.perf_counter()
    for i, (titulo, target) in enumerate(zip(test["titulo"], test["target"]), 1):
        clave = f"{modelo}||{target}||{titulo}"
        if clave not in cache:
            msg = cliente.messages.create(
                model=modelo, max_tokens=1024, system=INSTRUCCIONES,
                messages=[{"role": "user", "content": f"Entidad: {target}\nTitular: {titulo}"}])
            texto = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            cache[clave] = {"respuesta": texto, "in": msg.usage.input_tokens, "out": msg.usage.output_tokens}
            nuevas += 1
            if nuevas % 25 == 0:
                json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"  Haiku: {i}/{len(test)} titulares")
            if pausa:
                time.sleep(pausa)
        r = cache[clave]
        preds.append(_parsear(r["respuesta"]))
        tok_in += r["in"]
        tok_out += r["out"]
    json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    costo = tok_in * PRECIO_ENTRADA + tok_out * PRECIO_SALIDA
    sin = sum(p == "sin_respuesta" for p in preds)
    return {"pred": preds, "detalle": f"{modelo}, zero-shot, {tok_in:,} tokens de entrada y {tok_out:,} de salida"
                                      + (f", {sin} sin respuesta válida" if sin else ""),
            "segundos": time.perf_counter() - t0, "costo_usd": costo}
