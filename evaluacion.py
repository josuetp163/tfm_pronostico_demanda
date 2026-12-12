"""Evaluación común de los modelos de pronóstico (sección 1 de Modelado.ipynb; también la usará la simulación).

Todos los modelos entregan lo mismo: un array de trayectorias de demanda semanal `(producto, semana, trayectoria)`.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import special, stats

H = 8  # semanas del horizonte
CUANTILES = np.array([0.50, 0.80, 0.90, 0.95, 0.99])
N_TRAYECTORIAS = 1000


# ---------------------------------------------------------------- demanda en R + L
def perfil_acumulado(diario, origen):
    """Fracción de la venta semanal cubierta tras 0, 1, ..., 7 días (lunes = 1), solo con datos anteriores al origen."""
    v = diario[diario["lanzado"] & ~diario["venta_faltante"] & (diario["fecha"] < origen)]
    peso = v.groupby(v["fecha"].dt.dayofweek)["venta"].sum().reindex(range(7), fill_value=0)
    return np.concatenate([[0.0], (peso / peso.sum()).cumsum().to_numpy()])


def pesos_horizonte(dias, perfil, h=H):
    """Matriz (producto, semana): qué parte de cada semana entra en los primeros `dias` días (R + L)."""
    dias = np.asarray(dias)
    assert dias.max() <= 7 * h, "R + L supera el horizonte"
    return perfil[np.clip(dias[:, None] - 7 * np.arange(h), 0, 7)]


def acumular(y, pesos):
    """Demanda en R + L a partir de la semanal: `y` es (producto, semana) o (producto, semana, trayectoria)."""
    return np.einsum("ph...,ph->p...", y, pesos)


# ---------------------------------------------------------------- distribución
def trayectorias_nb(media, alfa, rho=0.0, n=N_TRAYECTORIAS, semilla=42):
    """Trayectorias con binomial negativa: varianza = media + alfa · media². `rho` es la correlación entre semanas
    del mismo producto (cópula gaussiana): con rho > 0 un producto que se equivoca una semana tiende a repetirlo."""
    rng = np.random.default_rng(semilla)
    media = np.maximum(np.asarray(media, float), 1e-6)
    alfa = np.maximum(np.broadcast_to(np.asarray(alfa, float), media.shape), 1e-6)
    comun, propio = rng.standard_normal((media.shape[0], 1, n)), rng.standard_normal((*media.shape, n))
    u = stats.norm.cdf(np.sqrt(rho) * comun + np.sqrt(1 - rho) * propio)
    r = 1 / alfa
    return _ppf_nb(u, r[..., None], (r / (r + media))[..., None]).astype(np.float32)


def _ppf_nb(u, r, p, bloque=20_000_000):
    """Cuantil de la binomial negativa, igual que stats.nbinom.ppf pero mucho más rápido: para cada producto y semana se calcula
    una vez la función de distribución acumulada y se buscan en ella todas las trayectorias."""
    n = u.shape[-1]
    uu = u.reshape(-1, n)
    rr = np.broadcast_to(r, u.shape[:-1] + (1,)).reshape(-1)
    pp = np.broadcast_to(p, u.shape[:-1] + (1,)).reshape(-1)
    tope = int(np.nanmax(stats.nbinom.ppf(uu.max(axis=1), rr, pp))) + 2  # mayor valor necesario
    k = np.arange(tope)
    salida = np.empty(uu.shape, dtype=np.float64)
    paso = max(bloque // tope, 1)
    for a in range(0, len(uu), paso):
        acum = special.betainc(rr[a:a + paso, None], k[None, :] + 1.0, pp[a:a + paso, None])  # P(X ≤ k)
        for f in range(acum.shape[0]):
            salida[a + f] = np.searchsorted(acum[f], uu[a + f], side="left")
    return salida.reshape(u.shape)


# ---------------------------------------------------------------- datos de un pliegue
@dataclass
class Pliegue:
    nombre: str
    origen: pd.Timestamp
    productos: pd.Index
    y: np.ndarray            # demanda semanal real (producto, semana)
    vale: np.ndarray         # semanas que se evalúan
    sin_censura: np.ndarray  # semanas sin días censurados
    d: np.ndarray            # demanda real en R + L, medida día a día
    vale_d: np.ndarray       # productos con R + L evaluable
    d_sin_censura: np.ndarray
    pesos: np.ndarray        # parte de cada semana dentro de R + L
    escala: np.ndarray       # error absoluto medio del naïve semanal en el entrenamiento
    escala_cuad: np.ndarray  # error cuadrático medio del naïve semanal
    escala_d: np.ndarray     # error absoluto medio del naïve en R + L


def preparar_pliegue(nombre, origen, df, diario, atributos, h=H):
    """Reúne lo necesario para evaluar un origen. Las escalas solo usan datos anteriores al origen."""
    origen = pd.Timestamp(origen)
    productos = pd.Index(sorted(df["unique_id"].unique()), name="producto")
    semanas = pd.date_range(origen, periods=h, freq="7D")

    def ancho(col, relleno):
        t = df[df["ds"].isin(semanas)].pivot(index="unique_id", columns="ds", values=col)
        return t.reindex(index=productos, columns=semanas).fillna(relleno).to_numpy()

    y = ancho("y", np.nan).astype(float)
    vale = ancho("usar_en_perdida", False).astype(bool) & np.isfinite(y)
    sin_censura = ancho("sin_censura", False).astype(bool)

    # Demanda real en R + L, con la venta diaria
    dias = atributos.loc[productos, "R_mas_L"].to_numpy()
    v = diario[diario["producto"].isin(productos) & diario["fecha"].ge(origen) & diario["fecha"].lt(origen + pd.DateOffset(weeks=h))]
    v = v[(v["fecha"] - origen).dt.days.to_numpy() < pd.Series(dias, index=productos).reindex(v["producto"]).to_numpy()]
    bueno = v["lanzado"] & ~v["venta_faltante"] & ~v["sin_surtido"]
    g = v.assign(bueno=bueno).groupby("producto").agg(d=("venta", "sum"), n=("bueno", "sum"), c=("censurada", "sum")).reindex(productos)

    # Escalas: error del naïve en el entrenamiento
    tr = df[(df["ds"] < origen) & df["usar_en_perdida"]].pivot(index="unique_id", columns="ds", values="y")
    tr = tr.reindex(index=productos, columns=pd.date_range(df["ds"].min(), origen - pd.DateOffset(weeks=1), freq="7D")).to_numpy(float)
    dif = np.diff(tr, axis=1)
    pesos = pesos_horizonte(dias, perfil_acumulado(diario, origen), h)
    # Naïve en R + L: lo vendido en el mismo tramo, ceil((R + L) / 7) semanas antes
    ventanas = np.lib.stride_tricks.sliding_window_view(tr, h, axis=1)  # (producto, inicio, semana)
    w = np.where(pesos[:, None, :] > 0, np.nan_to_num(ventanas, nan=np.inf), 0) * np.where(pesos > 0, pesos, 0)[:, None, :]
    acum = w.sum(2)
    acum[~np.isfinite(acum)] = np.nan
    saltos = np.ceil(dias / 7).astype(int)
    escala_d = np.array([np.nanmean(np.abs(a[s:] - a[:-s])) for a, s in zip(acum, saltos)])
    return Pliegue(nombre, origen, productos, y, vale, sin_censura, g["d"].to_numpy(float), (g["n"] == dias).to_numpy(),
                   (g["c"] == 0).to_numpy(), pesos, np.nanmean(np.abs(dif), axis=1), np.nanmean(dif**2, axis=1), escala_d)


# ---------------------------------------------------------------- métricas
def pinball(y, q, tau):
    """Pérdida del cuantil: quedarse corto cuesta tau por unidad y pasarse cuesta 1 − tau."""
    return np.maximum(tau * (y - q), (tau - 1) * (y - q))


def crps(y, muestras, ordenadas=False):
    """CRPS a partir de trayectorias (última dimensión): E|X − y| − ½ E|X − X'|, con el estimador insesgado."""
    x = muestras if ordenadas else np.sort(muestras, axis=-1)
    n = x.shape[-1]
    i = np.arange(1, n + 1, dtype=np.float64)
    return np.abs(x - y[..., None]).mean(-1, dtype=np.float64) - (x @ (2 * i - n - 1)) / (n * (n - 1))


def _cuantil(x, tau):
    """Cuantil de trayectorias ya ordenadas: el menor valor con al menos tau de probabilidad acumulada."""
    return x[..., max(int(np.ceil(tau * x.shape[-1])) - 1, 0)]


def _medidas(y, m, semilla=0):
    """Medidas sin escalar de cada observación. `m` son las trayectorias en la última dimensión."""
    x = np.sort(m, axis=-1)  # se ordena una sola vez para todos los cuantiles y el CRPS
    n = x.shape[-1]
    media = x.mean(-1, dtype=np.float64)
    debajo = (x < y[..., None]).mean(-1)
    igual = (x == y[..., None]).mean(-1)
    q50 = _cuantil(x, 0.5)
    r = {"y": y, "media": media, "ae": np.abs(y - q50), "se": (y - media) ** 2, "crps": crps(y, x, ordenadas=True),
         "cob80": (y >= _cuantil(x, 0.1)) & (y <= _cuantil(x, 0.9)),
         # PIT aleatorizado: uniforme entre 0 y 1 si la distribución está bien calibrada, también con conteos
         "pit": debajo + np.random.default_rng(semilla).random(y.shape) * igual}
    for t in CUANTILES:
        q = _cuantil(x, t)
        r[f"pb{t:.2f}"] = pinball(y, q, t)
        r[f"bajo{t:.2f}"] = y <= q
    return r


def evaluar(pl, muestras, modelo):
    """Dos tablas con una fila por observación: `semana` (producto y semana) y `rl` (producto, acumulado en R + L)."""
    assert muestras.shape[:2] == pl.y.shape, f"se esperaba {pl.y.shape} y llegó {muestras.shape[:2]}"
    assert np.isfinite(muestras).all() and (muestras >= 0).all(), "hay trayectorias negativas o no válidas"
    n, h = pl.y.shape
    t = pd.DataFrame({k: v.ravel() for k, v in _medidas(pl.y, muestras).items()})
    t = t.assign(producto=np.repeat(pl.productos, h), paso=np.tile(np.arange(1, h + 1), n), vale=pl.vale.ravel(),
                 sin_censura=pl.sin_censura.ravel(), escala=np.repeat(pl.escala, h), escala_cuad=np.repeat(pl.escala_cuad, h))
    d = pd.DataFrame(_medidas(pl.d, acumular(muestras, pl.pesos).astype(np.float32)))
    d = d.assign(producto=pl.productos, vale=pl.vale_d, sin_censura=pl.d_sin_censura, escala=pl.escala_d)
    return {k: x[x["vale"]].drop(columns="vale").assign(modelo=modelo, pliegue=pl.nombre) for k, x in {"semana": t, "rl": d}.items()}


def _por_producto(t, col, escala="escala"):
    """Media del error escalado: primero por producto (todas sus observaciones) y después entre productos."""
    x = (t[col] / t[escala]).where(t[escala] > 0)
    return x.groupby(t["producto"]).mean().mean()


def metricas(t):
    """Métricas de una tabla de `evaluar`. Las escaladas valen 1 cuando igualan el error medio del naïve."""
    r = {"CRPS esc.": _por_producto(t, "crps"), "MASE": _por_producto(t, "ae")}
    if "escala_cuad" in t:
        x = (t["se"] / t["escala_cuad"]).where(t["escala_cuad"] > 0)
        r["RMSSE"] = np.sqrt(x.groupby([t["pliegue"], t["producto"]]).mean()).mean()
    r["Sesgo (%)"] = (t["media"].sum() / t["y"].sum() - 1) * 100
    for c in CUANTILES[1:]:
        r[f"Pinball {c:.2f}"] = _por_producto(t, f"pb{c:.2f}")
    r["Cob. 80 % (%)"] = t["cob80"].mean() * 100
    r["≤ q95 (%)"] = t["bajo0.95"].mean() * 100
    return pd.Series(r)


def tabla_metricas(t, por="modelo"):
    """Métricas agrupadas por modelo (o por las columnas que se indiquen)."""
    por = [por] if isinstance(por, str) else list(por)
    return pd.DataFrame({k if len(por) > 1 else k[0]: metricas(g) for k, g in t.groupby(por)}).T.rename_axis(por)


# ---------------------------------------------------------------- calibración de la distribución
def ajustar_nb(cv, col, encoger=30):
    """Calibra la binomial negativa alrededor de un pronóstico medio con sus propios errores de entrenamiento.

    `cv` tiene unique_id, ds, cutoff, y y la columna `col` con el pronóstico hecho en cada `cutoff`
    (validación cruzada dentro del entrenamiento). Devuelve:
    - `alfa` por producto: varianza del error = media + alfa · media² (método de los momentos), encogido hacia el valor
      común del modelo cuando el producto tiene pocas observaciones (peso n / (n + encoger));
    - `rho`: correlación media entre los errores tipificados de semanas distintas del mismo origen.
    """
    mu = cv[col].clip(lower=0)
    e = cv["y"] - mu
    s = pd.DataFrame({"num": e**2 - mu, "den": mu**2, "id": cv["unique_id"]}).groupby("id").agg(
        num=("num", "sum"), den=("den", "sum"), n=("num", "size"))
    comun = float(np.clip(s["num"].sum() / s["den"].sum(), 0.01, 10))
    propio = (s["num"] / s["den"]).where(s["den"] > 0).clip(0.01, 10).fillna(comun)
    w = s["n"] / (s["n"] + encoger)
    alfa = np.exp(w * np.log(propio) + (1 - w) * np.log(comun))

    var = mu + alfa.reindex(cv["unique_id"]).to_numpy() * mu**2
    z = e / np.sqrt(np.maximum(var, 0.25))
    paso = ((cv["ds"] - cv["cutoff"]).dt.days // 7).to_numpy()
    tabla = pd.DataFrame({"z": z.to_numpy(), "id": cv["unique_id"].to_numpy(), "c": cv["cutoff"].to_numpy(), "h": paso})
    m = tabla.pivot_table(index=["id", "c"], columns="h", values="z").dropna().to_numpy()
    corr = np.corrcoef(m.T)
    rho = float(np.clip(corr[np.triu_indices_from(corr, 1)].mean(), 0, 0.9))
    return alfa.rename("alfa"), rho, comun


NOMBRES_MLFLOW = {"CRPS esc.": "crps_esc", "MASE": "mase", "RMSSE": "rmsse", "Sesgo (%)": "sesgo_pct",
                  "Pinball 0.80": "pinball_080", "Pinball 0.90": "pinball_090", "Pinball 0.95": "pinball_095",
                  "Pinball 0.99": "pinball_099", "Cob. 80 % (%)": "cobertura80_pct", "≤ q95 (%)": "bajo_q95_pct"}


def para_mlflow(serie, prefijo):
    """Pasa una fila de `tabla_metricas` a nombres válidos en MLflow, p. ej. 'rl/crps_esc'."""
    return {f"{prefijo}/{NOMBRES_MLFLOW[k]}": float(v) for k, v in serie.items() if k in NOMBRES_MLFLOW and np.isfinite(v)}


# ---------------------------------------------------------------- trayectorias a partir de resultados guardados
def unificar_parametros(par):
    """Formato común (modelo, pliegue, producto, paso, media, alfa, rho). Las referencias guardan una sola media para las 8 semanas."""
    if "paso" not in par:
        par = par.loc[par.index.repeat(H)].assign(paso=np.tile(np.arange(1, H + 1), len(par)))
    return par[["modelo", "pliegue", "producto", "paso", "media", "alfa", "rho"]].reset_index(drop=True)


def trayectorias_desde(par, modelo, pl, n=N_TRAYECTORIAS, semilla=42):
    """Regenera las trayectorias de un modelo en un pliegue a partir de sus parámetros guardados (misma semilla = mismas trayectorias)."""
    q = par[(par["modelo"] == modelo) & (par["pliegue"] == pl.nombre)]
    media = q.pivot(index="producto", columns="paso", values="media").reindex(pl.productos).to_numpy()
    alfa = q.pivot(index="producto", columns="paso", values="alfa").reindex(pl.productos).to_numpy()
    assert np.isfinite(media).all(), f"faltan parámetros de {modelo} en {pl.nombre}"
    return trayectorias_nb(media, alfa, float(q["rho"].iloc[0]), n=n, semilla=semilla)


def mezclar(trayectorias):
    """Combinación de modelos como mezcla: el mismo número de trayectorias de cada uno, tomadas de tramos distintos
    para que no compartan los números aleatorios. Conserva la dependencia entre semanas de cada trayectoria."""
    k, n = len(trayectorias), trayectorias[0].shape[-1]
    tramo = n // k
    return np.concatenate([t[..., i * tramo:(i + 1) * tramo] for i, t in enumerate(trayectorias)], axis=-1)
