# garmin-exporter

Exporta **todos los sensores** de Garmin Connect (sueño, FC, estrés, Body Battery, SpO2,
respiración, HRV, pasos, etc.) para un rango de fechas, en JSON crudo + CSV listos para análisis.

## Uso

```bash
uv run garmin_exporter.py --start 2025-01-01 --end 2025-01-15
```

La primera vez pide email, contraseña (y código MFA si lo tienes). La sesión se guarda en
`~/.garminconnect`, así que las siguientes ejecuciones no piden nada.
También puedes usar las variables `GARMIN_EMAIL` / `GARMIN_PASSWORD`.

| Opción | Descripción |
|---|---|
| `--start` / `--end` | Rango (YYYY-MM-DD). `--end` por defecto = hoy |
| `--metrics sleep,hrv,...` | Solo algunas métricas (por defecto todas) |
| `--out carpeta` | Carpeta de salida (por defecto `exports/`) |
| `--refresh` | Volver a descargar días ya guardados |
| `--from-raw` | No descarga nada: regenera los CSV desde el JSON ya guardado |
| `--tz Europe/Madrid` | Zona horaria para columnas `*_local` (por defecto la de tu perfil Garmin) |

Métricas: `sleep, heart_rate, stress, body_battery, body_battery_events, respiration, spo2, hrv,
steps, daily_summary, resting_hr, intensity_minutes, floors, training_readiness, activities`.

## Salida

```
exports/
  raw/<métrica>/<fecha>.json        # respuesta original de Garmin (no se pierde nada)
  csv_<inicio>_<fin>/
    <métrica>__summary.csv          # 1 fila por día con todos los valores escalares
    <métrica>__<serie>.csv          # 1 fila por muestra de cada serie temporal
```

Ejemplos de series: `sleep__sleepLevels.csv` (fases: 0 profundo, 1 ligero, 2 REM, 3 despierto),
`sleep__sleepHeartRate.csv`, `sleep__hrvData.csv`, `sleep__wellnessEpochSPO2DataDTOList.csv`,
`sleep__sleepMovement.csv`, `heart_rate__heartRateValues.csv`, `stress__stressValuesArray.csv`,
`stress__bodyBatteryValuesArray.csv`, `respiration__respirationValuesArray.csv`, `hrv__hrvReadings.csv`.

Cada timestamp en milisegundos recibe columnas `_utc` y `_local`; los textos `*GMT` reciben `_local`.
Valores negativos (p. ej. estrés `-1`/`-2`) significan "sin medición / actividad" en Garmin.

```python
import pandas as pd
hr = pd.read_csv("exports/csv_2025-01-01_2025-01-15/sleep__sleepHeartRate.csv", parse_dates=["startGMT_local"])
```

Los días pasados ya descargados se reutilizan; el día de hoy siempre se vuelve a descargar.

## Interfaz (todo desde el navegador)

```bash
uv run streamlit run app.py
```

Se abre en http://localhost:8501 con 5 secciones:

| Sección | Qué hace |
|---|---|
| **Grabar noche** | Empezar/parar la grabación; gestionar grabaciones (seleccionar, añadir una nota como «prueba» o «cena tarde», borrar con confirmación: van a la Papelera de macOS junto con sus clips y se pueden recuperar); revisar cualquier grabación sin Garmin (gráfica de sonido y clips), elegir micrófono y nº de clips. Estado en directo: duración, nivel, clips, huecos, si `caffeinate` está activo y si el Mac está enchufado |
| **Datos Garmin** | Exportar un rango de fechas y ver las fases por noche |
| **Analizar** | Lanzar el análisis (umbrales automáticos o manuales) y ver el resumen por noche |
| **Explorar noche** | Gráfica sincronizada: fases, sonido con cada ronquido/ruido marcado, SpO2, pulso y movimiento |
| **Verificar con clips** | Escuchar el clip de cada evento y marcar si la clasificación es correcta (y qué era). Calcula el % de acierto por tipo y muestra clips sin evento detectado (posibles fallos). Se guarda en `snore/labels.csv` |
| **Registros** | Errores y salida de todo lo que se ejecuta. `snore/logs/app.log` (acciones, salida de exportaciones/análisis, errores con traceback; rota a los 2 MB) y `snore/logs/record_<fecha>.log` (uno por grabación) |

**caffeinate** viene con macOS (no hay que instalar nada). El grabador lo activa al empezar y lo desactiva al
parar, aunque se cierre de golpe. Aun así, deja la **tapa abierta y el Mac enchufado**: con la tapa cerrada
un portátil se suspende igualmente. Si se pierde un rato de grabación, se avisa como "hueco" y ese tiempo
no cuenta en el análisis.

## Ronquidos y ruidos nocturnos (cruce con Garmin)

El reloj no tiene micrófono, así que los ronquidos y ruidos (vecinos, portazos, golpes, tráfico) se graban con el portátil (o cualquier app) y se cruzan
con las fases de sueño, SpO2, FC, respiración y movimiento de Garmin.

También se puede usar todo desde la terminal:

**1. Grabar la noche** (portátil cerca de la cama y enchufado; Ctrl+C por la mañana):

```bash
uv run snore_record.py --clips 300
```

No guarda el audio completo: solo el volumen y el tono cada 0,5 s en `snore/<fecha>.csv`.
`--clips 300` guarda hasta 300 clips: cada sonido fuerte abre uno que empieza 5 s antes y sigue mientras haya
sonidos, hasta 5 s después del último (máximo `--clip-max` s, 30 por defecto). No hay espera entre clips, así que
un ruido justo después de otro también queda grabado. Sirven para comprobar que de verdad eran ronquidos o ruidos.
Si hay actividad continua más de 2 minutos (ronquidos seguidos), pasa a **muestreo**: un clip cada 5 minutos hasta que
haya 1 minuto de silencio, así 2 h de ronquidos ocupan ~30 clips y no ~240. Los **golpes secos** (portazos, chasquidos)
tienen clip **siempre**, también durante el muestreo, y el 20 % de los clips se reserva para ellos. `caffeinate` se gestiona solo (`--no-caffeinate` para desactivarlo).
La primera vez macOS pedirá permiso de micrófono para la Terminal.

**2. Exportar esa noche de Garmin y cruzar:**

```bash
uv run garmin_exporter.py --start 2025-01-01 --end 2025-01-17
```

```bash
uv run snore_analyze.py
```

Se detecta como ronquido una serie de ≥3 sonidos graves (60–500 Hz), de 0,3–4 s, al menos 10 dB por encima
del ruido de fondo y repetidos al ritmo de la respiración (cada 2–12 s). Los ruidos sueltos (puertas, coches) se descartan.

**Autocalibración (automática, cada noche):**
- **Umbrales:** se calculan con el ruido de fondo de esa noche y esa habitación (un ventilador o la calle
  suben el listón; una habitación silenciosa lo baja). Para fijarlos a mano: `--threshold` y `--noise-threshold` (dB).
- **Tus propios ruidos:** con la hora en que Garmin dice que te dormiste, los sonidos entre que empiezas a grabar
  y te duermes (mantas, darte la vuelta) se usan para aprender cómo suenan *tus* movimientos (duración, volumen,
  lo seco que es el sonido). Durante la noche, un sonido parecido que coincide con movimiento en Garmin se marca
  como **"ruido tuyo"** y no cuenta como ruido externo. Por eso conviene **empezar a grabar al meterte en la cama**:
  hacen falta al menos 5 sonidos antes de dormirte.
- **Movimiento:** "te moviste" significa estar por encima del percentil 90 de movimiento de esa misma noche.
- De paso, informa de cuánto tardaste en dormirte desde que empezaste a grabar.

¿Usas otra app? Pasa un CSV con `start,end` o `start,duration_s` (hora local):

```bash
uv run snore_analyze.py --events mis_ronquidos.csv
```

Resultados en `snore/analysis/`:
- `nights.csv`: minutos roncando, % de cada fase con ronquido, SpO2/FC roncando vs no, distribución por hora.
- `episodes.csv`: cada episodio con fase, caída de SpO2, FC antes/después y movimiento (un cambio de postura suele cortarlo).
- `noises.csv`: cada ruido que no es ronquido mientras dormías, con su tipo (golpe/portazo, ruido corto,
  intermitente, continuo), volumen sobre el fondo, fase de sueño y si reaccionaste:
  **te despertó**, **aligeró el sueño** (p. ej. de profundo a ligero) o **pulso + movimiento**.
  Los que suenan como tus movimientos y coinciden con movimiento en Garmin se marcan como `source = tú`.
- `minutes.csv`: línea temporal minuto a minuto con todo junto.

Para saber si el ruido te afecta de verdad, se repite la misma prueba en momentos tranquilos al azar
(el "nivel de azar"). Si los ruidos van seguidos de reacción bastante más a menudo que ese nivel, te están molestando.
Limitaciones: Garmin da fases y movimiento por minuto y pulso cada ~2 min, y apenas detecta despertares
cortos, así que un microdespertar de segundos puede pasar desapercibido. Con varias noches el resultado es más fiable.
