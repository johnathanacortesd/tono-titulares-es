# Guía paso a paso (Windows)

## 1. Preparar la carpeta
1. Descomprime el proyecto, por ejemplo en `C:\Users\corte\Videos\tono-titulares-es`.
2. Entra a la carpeta en el Explorador, escribe `cmd` en la barra de direcciones y presiona Enter.
3. Escribe, una línea a la vez:
   ```
   py -m venv venv
   venv\Scripts\activate.bat
   python -m pip install -r requirements.txt
   ```
   Si alguna librería falla con un error de *Microsoft Visual C++*, tu versión de Python es muy nueva para ella:
   instala Python 3.12 y repite este paso.

## 2. Clave de Anthropic (solo para la parte de Haiku)
1. Copia `.env.example`, renombra la copia a `.env` y ábrela con `notepad .env`.
2. Pega tu clave nueva de console.anthropic.com y guarda.
3. El código siempre se conecta a `https://api.anthropic.com`, así que una variable `ANTHROPIC_BASE_URL`
   vieja no puede desviar tu clave.

## 3. Revisar los datos (gratis)
```
python datos.py
```
La primera vez descarga los titulares de Hugging Face y guarda una copia en `datos/`. Debe mostrar
train 1370, dev 459 y test 609, con el porcentaje de cada tono.

## 4. Primera corrida sin costo
```
python evaluar.py --sin-haiku --sin-embeddings
```
Compara la clase mayoritaria con TF-IDF + regresión logística. Tarda segundos.

## 5. Agregar embeddings (opcional, gratis pero pesado)
```
python -m pip install sentence-transformers
python evaluar.py --sin-haiku
```
Instala PyTorch y descarga un modelo de unos 470 MB la primera vez. Si no se instala en tu Python, sigue sin
este modelo: el proyecto funciona igual con `--sin-embeddings`.

## 6. Corrida completa con Haiku
```
python evaluar.py
```
- Clasifica los 609 titulares de prueba con Claude Haiku. Cuesta centavos de dólar; el costo exacto sale en la tabla.
- Si se corta, vuelve a correrlo: lo ya clasificado queda en `resultados/cache_haiku.json` y no se cobra de nuevo.
- Si no instalaste sentence-transformers, usa `python evaluar.py --sin-embeddings`.

## 7. Experimento 2: Haiku con ejemplos (few-shot)
```
python experimento_fewshot.py
```
- Hace unas 2.000 llamadas, 5 a la vez. Tarda entre 15 y 25 minutos y cuesta alrededor de 0,25 USD.
- Si ves mensajes de reintento o va muy lento, tu cuenta tiene un límite bajo de solicitudes por minuto:
  detenlo con Ctrl + C y corre `python experimento_fewshot.py --hilos 3`. Retoma donde iba.
- Si vuelves a correr `evaluar.py` después, corre otra vez este experimento: no paga de nuevo gracias a la caché.

## 8. Qué mirar en los resultados
- **F1 macro con su intervalo:** si los intervalos de dos modelos no se tocan, la diferencia es clara.
- **McNemar:** p menor que 0,05 significa que un modelo es mejor que otro de verdad, no por suerte.
- **Costo por 1.000 titulares:** cuánto cuesta cada punto de mejora.
- **Matriz de confusión:** qué tonos confunde el mejor modelo (casi siempre neutral con los otros dos).

## 9. Subirlo a GitHub
1. En github.com: **+** → **New repository** → nombre `tono-titulares-es`, **Public** → **Create repository**.
2. **Uploading an existing file** y arrastra: los archivos `.py`, `README.md`, `GUIA.md`, `requirements.txt` y la
   carpeta `resultados` (sin `cache_haiku.json`).
3. **No subas** `.env`, `venv` ni `datos`.
4. La web no sube los archivos que empiezan con punto: crea `.gitignore` y `.env.example` con
   **Add file → Create new file**, copiando el contenido de los de tu carpeta.
