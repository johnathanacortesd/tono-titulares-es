# ¿Le gana un modelo gratuito a la IA? Tono de titulares en español

Proyecto personal de análisis de datos. En monitoreo de medios, clasificar el **tono** de cada noticia hacia una marca
o persona (negativo, neutral o positivo) es una tarea diaria. Hoy se puede hacer con modelos clásicos que corren gratis
en un computador o con modelos de IA que se pagan por uso. **¿Cuánto mejor es la IA, de verdad, y cuánto cuesta?**

Comparo tres enfoques sobre el **mismo conjunto de prueba**, con intervalos de confianza y pruebas de hipótesis,
para que la conclusión no dependa de la suerte de la muestra.

## Resultados

<!-- RESULTADOS_INICIO -->
Conjunto de prueba: **609 titulares** que ningún modelo vio al entrenar ni al elegir parámetros.

| Modelo | Exactitud (IC 95 %) | F1 macro (IC 95 %) | Costo por 1.000 titulares |
|---|---|---|---|
| Clase mayoritaria (referencia) | 39,6% (35,6%–43,3%) | 0,189 (0,175–0,202) | 0 USD |
| TF-IDF + regresión logística | 65,0% (61,1%–68,6%) | 0,643 (0,603–0,680) | 0 USD |
| Claude Haiku (zero-shot) | 60,4% (56,7%–64,0%) | 0,598 (0,560–0,634) | 0,082 USD |

**Prueba de McNemar** (H0: los dos modelos se equivocan igual de seguido):

- TF-IDF + regresión logística vs. Claude Haiku (zero-shot): solo acierta el primero en 144 titulares y solo el segundo en 116; p = 0,0938 → **sin diferencia significativa** (α = 0,05).

![comparacion_modelos.png](resultados/comparacion_modelos.png)

![matriz_confusion.png](resultados/matriz_confusion.png)
<!-- RESULTADOS_FIN -->

## Experimento 2: ¿mejora Haiku si le damos ejemplos?

Se prueban 1, 3 y 5 ejemplos por tono. La cantidad se elige **solo con el conjunto de validación** y la versión
elegida se evalúa **una única vez** en el conjunto de prueba, para no ajustar las instrucciones mirando el resultado
final.

<!-- FEWSHOT_INICIO -->
Ejemplos elegidos al azar (semilla fija) del conjunto de entrenamiento, la misma cantidad por tono.

**Paso 1, elección en validación** (el conjunto de prueba no se usa aquí):

| Ejemplos por tono | F1 macro en validación (IC 95 %) |
|---|---|
| 1 | 0,641 (0,594–0,686) |
| 3 | 0,654 (0,610–0,698) |
| 5 | 0,658 (0,612–0,702) ← elegida |

**Paso 2, una sola evaluación en prueba:** Claude Haiku (few-shot, 15 ejemplos) logra exactitud 68,8% (65,4%–72,4%) y F1 macro 0,684 (0,650–0,720), con un costo de 0,142 USD por 1.000 titulares.

- Frente a TF-IDF + regresión logística: solo acierta el few-shot en 132 titulares y solo el otro en 109; p = 0,1563 → **sin diferencia significativa**.
- Frente a Claude Haiku (zero-shot): solo acierta el few-shot en 72 titulares y solo el otro en 21; p < 0,0001 → **diferencia significativa**.

Costo total del experimento (validación + prueba): 0,224 USD.

![comparacion_con_fewshot.png](resultados/comparacion_con_fewshot.png)
<!-- FEWSHOT_FIN -->

## Datos
[`pysentimiento/spanish-targeted-sentiment-headlines`](https://huggingface.co/datasets/pysentimiento/spanish-targeted-sentiment-headlines)
(Hugging Face): 2.439 filas de titulares de prensa en español, principalmente de medios argentinos, cada una con una
entidad (por ejemplo, un político o un partido) y el tono del titular **hacia esa entidad**. Viene dividido en
entrenamiento (1.371), validación (459) y prueba (609). Los datos se descargan desde el código; no se copian a este
repositorio.

El tono es *hacia la entidad*: un mismo titular puede ser negativo para una persona y positivo para otra. Por eso cada
modelo recibe la entidad junto con el titular.

## Método

| Modelo | Qué es | Costo |
|---|---|---|
| Clase mayoritaria | Siempre predice la clase más frecuente. Es el piso: cualquier modelo útil debe superarlo. | 0 |
| TF-IDF + regresión logística | Cuenta palabras y pares de palabras, y aprende pesos con scikit-learn. | 0 |
| Embeddings + regresión logística | Convierte cada titular en un vector de significado (sentence-transformers multilingüe) y aprende con scikit-learn. | 0 |
| Claude Haiku (zero-shot) | Modelo de IA por API, **sin ver ningún ejemplo etiquetado**: solo recibe instrucciones. | Por uso |

**Validación fuera de muestra.** El hiperparámetro de regularización (C) se elige **solo** con el conjunto de
validación. Luego cada modelo se reentrena con entrenamiento + validación y se evalúa **una única vez** en prueba.

**Métricas.** Exactitud y **F1 macro** (promedio del F1 de las tres clases; no premia a quien acierta solo la clase
más común).

**Intervalos de confianza al 95 %.** Por *bootstrap*: se remuestrea el conjunto de prueba 2.000 veces con reemplazo
y se toman los percentiles 2,5 y 97,5.

**Prueba de hipótesis de McNemar.** Para cada par de modelos se cuentan los titulares en los que acierta uno y falla
el otro. Si los dos fueran igual de buenos, esos casos se repartirían 50/50 (prueba binomial exacta). Un p-valor
menor que 0,05 indica una diferencia real.

**Costo.** Para Haiku se usa el conteo real de tokens que devuelve la API.

## Cómo correrlo
1. Python 3.10 o superior: `pip install -r requirements.txt`
2. Opcional, para el modelo de embeddings: `pip install sentence-transformers` (descarga PyTorch y unos 470 MB del modelo).
3. Opcional, para Haiku: copia `.env.example` como `.env` y pon tu clave de Anthropic.
4. `python evaluar.py` (o `python evaluar.py --sin-haiku --sin-embeddings` para lo mínimo).

Las respuestas de Haiku quedan guardadas en `resultados/cache_haiku.json`, así que repetir la evaluación no cuesta
de nuevo. La guía paso a paso para Windows está en [GUIA.md](GUIA.md).

## Estructura
```
datos.py              Descarga y prepara los titulares (entidad + titular + tono)
modelos_clasicos.py   Clase mayoritaria, TF-IDF y embeddings con regresión logística (scikit-learn)
modelo_haiku.py       Clasificación zero-shot con la API de Claude Haiku, caché y costo real
fewshot.py            Haiku con ejemplos del conjunto de entrenamiento, llamadas en paralelo y reintentos
estadistica.py        Intervalos de confianza por bootstrap y prueba de McNemar
evaluar.py            Experimento 1: corre todos los modelos, guarda resultados/ y actualiza este README
experimento_fewshot.py  Experimento 2: elige la cantidad de ejemplos en validación y evalúa una vez en prueba
```

## Limitaciones
- Los titulares son de un solo país y un solo periodo (campaña presidencial argentina de 2019); los resultados pueden
  cambiar con otros temas, como marcas o deportes.
- El conjunto no trae fechas, así que no se puede hacer una validación temporal (entrenar con noticias viejas y probar
  con nuevas), que sería la prueba más exigente.

---
*Proyecto con fines educativos. Desarrollado con apoyo de Claude (IA) como asistente de programación.*
