"""Seguimiento local de los experimentos con MLflow (equivalente a Weights & Biases, sin enviar nada fuera).

Todo se guarda en la carpeta `registros/`. El panel se abre con `abrir_mlflow.bat` en http://127.0.0.1:5000
"""
import hashlib
import importlib.metadata as im
import logging
import os
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"  # sin estadísticas de uso hacia fuera
os.environ["DO_NOT_TRACK"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import mlflow
import optuna
import pandas as pd
import pytorch_lightning as pl
import torch

RAIZ = Path(__file__).resolve().parent
REGISTROS = RAIZ / "registros"
REGISTROS.mkdir(exist_ok=True)
URI = f"sqlite:///{(REGISTROS / 'mlflow.db').as_posix()}"
URI_OPTUNA = f"sqlite:///{(REGISTROS / 'optuna.db').as_posix()}"

MODELOS, BUSQUEDA, PRUEBAS = "modelos", "busqueda_hiperparametros", "pruebas"

for nombre in ("mlflow", "alembic"):
    logging.getLogger(nombre).setLevel(logging.ERROR)
mlflow.set_tracking_uri(URI)
torch.set_float32_matmul_precision("high")  # aprovecha los Tensor Cores de la GPU
mlflow.set_system_metrics_sampling_interval(2)
mlflow.set_system_metrics_samples_before_logging(1)

_trial = None  # ensayo de Optuna en curso (lo usa el callback para cortar los malos ensayos)


def _experimento(nombre):
    """Activa el experimento y lo crea si no existe, con los ficheros dentro de registros/."""
    if mlflow.get_experiment_by_name(nombre) is None:
        mlflow.create_experiment(nombre, artifact_location=(REGISTROS / "artefactos" / nombre).as_uri())
    return mlflow.set_experiment(nombre)


def _huella_datos():
    """Huella corta del conjunto semanal, para saber con qué datos se entrenó cada modelo."""
    ruta = RAIZ / "data" / "procesados" / "semanal.parquet"
    return hashlib.sha256(ruta.read_bytes()).hexdigest()[:12] if ruta.exists() else "sin datos"


@contextmanager
def ejecucion(nombre, familia, params=None, etiquetas=None, experimento=MODELOS, anidada=False):
    """Registra una ejecución: parámetros, métricas, uso de CPU/GPU, duración y estado (también si falla)."""
    if not anidada:
        _experimento(experimento)
    with mlflow.start_run(run_name=nombre, nested=anidada, log_system_metrics=True) as run:
        mlflow.set_tags({
            "familia": familia, "datos": _huella_datos(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no",
            **{f"version_{lib}": im.version(lib) for lib in ("statsforecast", "mlforecast", "lightgbm", "neuralforecast", "torch")},
            **(etiquetas or {}),
        })
        if params:
            mlflow.log_params(params)
        inicio = time.time()
        try:
            yield run
        finally:
            mlflow.log_metric("tiempo_total_s", time.time() - inicio)


def registrar(metricas=None, tablas=None, figuras=None):
    """Añade a la ejecución activa métricas (dict), tablas (dict de DataFrames) y figuras (dict de figuras)."""
    if metricas:
        mlflow.log_metrics({k: float(v) for k, v in metricas.items()})
    for nombre, tabla in (tablas or {}).items():
        mlflow.log_text(tabla.to_csv(index=True), f"tablas/{nombre}.csv")
    for nombre, fig in (figuras or {}).items():
        mlflow.log_figure(fig, f"figuras/{nombre}.png")


class SeguimientoDL(pl.Callback):
    """Registra el entrenamiento de un modelo de neuralforecast en la ejecución activa de MLflow.

    Cada `cada` pasos: pérdida de entrenamiento, tasa de aprendizaje, norma del gradiente (total y por capa),
    velocidad y memoria de la GPU. En cada validación: pérdida de validación y mejor valor hasta el momento.
    `prefijo` separa las curvas cuando una ejecución entrena varios modelos (p. ej., 'pliegue1/'). Con `podar=True`,
    Optuna puede cortar el ensayo durante el entrenamiento según la pérdida de validación.
    """

    def __init__(self, cada=10, por_capa=True, prefijo="", podar=False):
        super().__init__()
        self.cada, self.por_capa, self.prefijo, self.podar = cada, por_capa, prefijo, podar
        self.grad, self.mejor, self.paso_mejor = {}, float("inf"), 0

    def _toca(self, paso):
        return paso % self.cada == 0

    def _log(self, metricas, paso=None):
        mlflow.log_metrics({self.prefijo + k: v for k, v in metricas.items()}, step=paso)

    def on_fit_start(self, trainer, modelo):
        self.grad, self.mejor, self.paso_mejor = {}, float("inf"), 0
        self.inicio = self.marca = time.time()
        self.paso_marca = 0
        mlflow.log_params({self.prefijo + "n_pesos": sum(p.numel() for p in modelo.parameters() if p.requires_grad),
                           self.prefijo + "dispositivo": str(modelo.device)})
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_before_optimizer_step(self, trainer, modelo, optimizador):
        # Con los gradientes ya calculados y antes del recorte, que Lightning aplica después
        if not self._toca(trainer.global_step + 1):
            return
        normas = {n: p.grad.detach().norm() for n, p in modelo.named_parameters() if p.grad is not None}
        if not normas:
            return
        self.grad = {"gradiente/total": torch.stack(list(normas.values())).norm().item()}
        if self.por_capa:
            self.grad |= {f"gradiente_capa/{n}": v.item() for n, v in normas.items()}

    def on_train_batch_end(self, trainer, modelo, salidas, batch, batch_idx):
        paso = trainer.global_step
        if not self._toca(paso):
            return
        ahora = time.time()
        perdida = salidas["loss"] if isinstance(salidas, dict) else salidas
        metricas = {"perdida/entrenamiento": float(perdida),
                    "entrenamiento/tasa_aprendizaje": trainer.optimizers[0].param_groups[0]["lr"],
                    "entrenamiento/pasos_por_segundo": (paso - self.paso_marca) / max(ahora - self.marca, 1e-9),
                    **self.grad}
        if torch.cuda.is_available():
            metricas["entrenamiento/memoria_gpu_max_mb"] = torch.cuda.max_memory_allocated() / 1e6
        self._log(metricas, paso)
        self.marca, self.paso_marca = ahora, paso

    def on_validation_end(self, trainer, modelo):
        valor = trainer.callback_metrics.get("ptl/val_loss")
        if trainer.sanity_checking or valor is None:
            return
        valor, paso = float(valor), trainer.global_step
        if valor < self.mejor:
            self.mejor, self.paso_mejor = valor, paso
        self._log({"perdida/validacion": valor, "perdida/validacion_mejor": self.mejor}, paso)
        if self.podar and _trial is not None:
            _trial.report(valor, step=paso)
            if _trial.should_prune():
                raise optuna.TrialPruned(f"cortado en el paso {paso}")

    def on_fit_end(self, trainer, modelo):
        self._log({"resumen/pasos": trainer.global_step, "resumen/tiempo_entrenamiento_s": time.time() - self.inicio})
        if self.paso_mejor:
            self._log({"resumen/mejor_validacion": self.mejor, "resumen/paso_mejor": self.paso_mejor})


def opciones_entrenamiento(cada=10, por_capa=True, prefijo="", podar=False):
    """Argumentos para cualquier modelo de neuralforecast: `NHITS(..., **opciones_entrenamiento())`."""
    return dict(callbacks=[SeguimientoDL(cada, por_capa, prefijo, podar)], logger=False, enable_progress_bar=False,
                enable_model_summary=False)


def buscar(nombre, objetivo, n_ensayos, familia="aprendizaje profundo", direccion="minimize", pruner=None, semilla=42,
           experimento=BUSQUEDA, errores=(ValueError, RuntimeError, FloatingPointError)):
    """Busca hiperparámetros con Optuna. Cada ensayo es una ejecución hija en MLflow.

    `objetivo(trial)` entrena el modelo y devuelve el error de validación. El estudio se guarda en disco: si se interrumpe,
    al volver a llamar con el mismo nombre continúa hasta completar `n_ensayos`.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudio = optuna.create_study(study_name=nombre, storage=URI_OPTUNA, load_if_exists=True, direction=direccion,
                                  sampler=optuna.samplers.TPESampler(seed=semilla),
                                  pruner=pruner or optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=200))
    estados = optuna.trial.TrialState
    hechos = len(estudio.get_trials(deepcopy=False, states=(estados.COMPLETE, estados.PRUNED)))

    def envuelto(trial):
        global _trial
        corte = None
        with ejecucion(f"{nombre}-{trial.number:03d}", familia, etiquetas={"busqueda": nombre}, anidada=True):
            _trial = trial
            try:
                valor = objetivo(trial)
                registrar({"objetivo": valor})
                mlflow.set_tag("estado_ensayo", "completo")
                return valor
            except optuna.TrialPruned as e:
                corte = e  # se relanza fuera, para que MLflow no lo marque como fallo
                mlflow.set_tag("estado_ensayo", "cortado")
            finally:
                _trial = None
                mlflow.log_params({f"hp_{k}": v for k, v in trial.params.items()})
        raise corte

    if n_ensayos - hechos <= 0:  # búsqueda ya completa (p. ej., al volver a ejecutar el notebook): no se duplica en MLflow
        return estudio
    with ejecucion(nombre, familia, {"n_ensayos": n_ensayos}, {"tipo": "busqueda"}, experimento=experimento):
        # Un ensayo que diverge (p. ej. tasa de aprendizaje alta) queda como fallido y la búsqueda sigue
        estudio.optimize(envuelto, n_trials=max(n_ensayos - hechos, 0), catch=errores)
        registrar(tablas={"ensayos": estudio.trials_dataframe()})
        if estudio.get_trials(deepcopy=False, states=(estados.COMPLETE,)):
            mlflow.log_params({f"mejor_{k}": v for k, v in estudio.best_params.items()})
            registrar({"mejor_objetivo": estudio.best_value})
            _figuras_busqueda(estudio)
    return estudio


def _figuras_busqueda(estudio):
    """Guarda los gráficos interactivos de la búsqueda. Si alguno no se puede calcular (pocos ensayos), avisa y sigue."""
    from optuna import visualization as vis
    for nombre, f in {"historia": vis.plot_optimization_history, "importancia": vis.plot_param_importances,
                      "coordenadas_paralelas": vis.plot_parallel_coordinate, "cortes": vis.plot_slice}.items():
        try:
            mlflow.log_figure(f(estudio), f"busqueda/{nombre}.html")
        except Exception as e:
            warnings.warn(f"No se pudo crear el gráfico '{nombre}': {e}")


def resumen(experimento=MODELOS):
    """Tabla con todas las ejecuciones de un experimento, la más reciente primero."""
    t = mlflow.search_runs(experiment_names=[experimento])
    if t.empty:
        return t
    t = t.rename(columns={"tags.mlflow.runName": "ejecución", "tags.familia": "familia", "status": "estado"})
    cols = [c for c in t if c.startswith(("metrics.", "params.")) and "system/" not in c and "gradiente_capa" not in c]
    return t[["ejecución", "familia", "estado", *cols]].rename(columns=lambda c: c.split(".", 1)[-1])


def borrar_anteriores(nombre, familia, experimento=MODELOS):
    """Borra las ejecuciones anteriores con el mismo nombre y familia, para que volver a ejecutar un notebook no las duplique.
    Úsese solo con resultados deterministas (p. ej., las referencias); MLflow las conserva en la papelera."""
    exp = mlflow.get_experiment_by_name(experimento)
    if exp is None:
        return 0
    previas = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{nombre}' and tags.familia = '{familia}'")
    for run_id in previas.get("run_id", []):
        mlflow.delete_run(run_id)
    return len(previas)
