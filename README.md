# Pronóstico probabilístico de demanda intermitente para la gestión de inventario

Código del Trabajo Final de Máster (Máster en Ciencia de Datos, UOC, área de Aprendizaje Profundo).

El trabajo compara modelos de pronóstico probabilístico de la demanda semanal de repuestos de automoción con demanda intermitente. Los modelos van desde referencias estadísticas (StatsForecast) hasta LightGBM (MLForecast) y redes neuronales profundas (DeepAR, N-HiTS y TFT con NeuralForecast). Después se evalúa su efecto sobre el inventario con una simulación de una política de revisión periódica (R, S).

## Estructura del repositorio

```
├── EDA.ipynb                     # 1. Análisis exploratorio de los datos
├── Preparacion_datos.ipynb       # 2. Limpieza, calendario, agregación semanal y particiones
├── Modelado.ipynb                # 3. Entrenamiento, búsqueda de hiperparámetros y evaluación de los modelos
├── Simulacion_inventario.ipynb   # 4. Simulación de inventario con los pronósticos
├── evaluacion.py                 # Evaluación común (trayectorias, cuantiles, CRPS, demanda en R + L)
├── seguimiento.py                # Seguimiento local de experimentos con MLflow
├── abrir_mlflow.bat              # Abre el panel de MLflow (WSL) en http://127.0.0.1:5000
├── requirements.txt              # Entorno de Windows (EDA y preparación)
├── requirements-wsl.txt          # Entorno de Ubuntu/WSL2 (modelado y simulación), versiones fijadas
├── figuras/                      # Figuras generadas por los cuadernos
├── data/                         # (no incluida) datos de la empresa y resultados intermedios
└── registros/                    # (no incluida) bases de datos de MLflow y Optuna
```

## Datos

Los datos son de una empresa y son confidenciales, por eso la carpeta `data/` no está en el repositorio (ver `.gitignore`). Para ejecutar los cuadernos hay que poner en `data/` estos tres ficheros:

- `Datos.xlsx`, con cuatro hojas:
  - `Venta`: unidades vendidas por producto y día (`producto`, `idSecuencia`, `udsVenta`).
  - `Stock`: unidades en stock por producto y día (`producto`, `idSecuencia`, `udsStock`).
  - `Promociones`: periodos de promoción por producto (`producto`, `idSecuenciaIni`, `idSecuenciaFin`).
  - `Calendario`: días de apertura y festivos de la tienda (`idSecuencia`, `bolOpen`, `bolHoliday`).
- `DatosCicloAprovisionamiento.xlsx`: días entre pedidos (R) y plazo de entrega (L) por producto (`producto`, `diasEntrePedidos`, `diasLeadtime`).
- `DatosPrecioMedio.xlsx`: precio medio en euros por producto (`producto`, `eurPrecioMedio`).

`idSecuencia` es la fecha en formato `AAAAMMDD`. Hay 1.000 productos.

Los cuadernos crean el resto de subcarpetas:

| Carpeta | Contenido | La genera |
|---|---|---|
| `data/cache/` | Copia en parquet de los Excel, para cargarlos más rápido | `EDA.ipynb` / `Preparacion_datos.ipynb` |
| `data/procesados/` | Panel diario y semanal, calendario, atributos y particiones | `Preparacion_datos.ipynb` |
| `data/resultados/` | Métricas, hiperparámetros y pronósticos de cada modelo | `Modelado.ipynb`, `Simulacion_inventario.ipynb` |

## Entornos

Se usan dos entornos de Python 3.12:

1. **Windows** (`.venv`), para `EDA.ipynb` y `Preparacion_datos.ipynb`:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Ubuntu en WSL2**, para `Modelado.ipynb` y `Simulacion_inventario.ipynb`. En el equipo de desarrollo, Smart App Control de Windows bloquea los componentes compilados de las librerías de Nixtla, así que el modelado se ejecuta en WSL2. Las versiones están fijadas en `requirements-wsl.txt`:

   ```bash
   uv venv --python 3.12 ~/venvs/tfm
   uv pip install --python ~/venvs/tfm/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   uv pip install --python ~/venvs/tfm/bin/python -r requirements-wsl.txt
   ```

   Los modelos profundos se entrenaron en una GPU NVIDIA RTX 5060 Laptop (8 GB) con CUDA 12.8. Sin GPU también funcionan, pero mucho más despacio.

## Orden de ejecución

| Paso | Cuaderno | Entorno | Entrada | Salida |
|---|---|---|---|---|
| 1 | `EDA.ipynb` | Windows | `data/*.xlsx` | Figuras del análisis exploratorio |
| 2 | `Preparacion_datos.ipynb` | Windows | `data/*.xlsx` | `data/procesados/` |
| 3 | `Modelado.ipynb` | WSL2 | `data/procesados/` | `data/resultados/`, `registros/` |
| 4 | `Simulacion_inventario.ipynb` | WSL2 | `data/procesados/`, `data/resultados/` | `data/resultados/simulacion_*` |

Notas:

- Las búsquedas de hiperparámetros de Optuna se guardan en `registros/optuna.db`. Si se interrumpe `Modelado.ipynb`, al volver a ejecutarlo las búsquedas siguen donde se quedaron.
- Las figuras se guardan en `figuras/`.

## Seguimiento de experimentos

`seguimiento.py` registra cada ejecución (parámetros, métricas, tiempos, uso de GPU y versiones de las librerías) en un MLflow local (`registros/mlflow.db`), con la telemetría desactivada. Nada sale del equipo. Para ver el panel:

```bash
# Desde WSL, en la carpeta del proyecto
~/venvs/tfm/bin/mlflow ui --backend-store-uri sqlite:///registros/mlflow.db --port 5000
```

En Windows basta con ejecutar `abrir_mlflow.bat` y abrir http://127.0.0.1:5000.

## Principales librerías

- [StatsForecast](https://github.com/Nixtla/statsforecast): modelos de referencia (ingenuo, Croston, SBA, ADIDA y TSB).
- [MLForecast](https://github.com/Nixtla/mlforecast) + [LightGBM](https://github.com/microsoft/LightGBM): modelo de árboles global.
- [NeuralForecast](https://github.com/Nixtla/neuralforecast): DeepAR, N-HiTS y TFT.
- [Optuna](https://optuna.org/): búsqueda de hiperparámetros.
- [MLflow](https://mlflow.org/): seguimiento de experimentos.
