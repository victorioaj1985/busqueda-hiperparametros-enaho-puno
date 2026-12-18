"""
config.py
---------
Configuración común a todos los scripts: rutas, variables, semilla,
colores de las gráficas y funciones de ayuda.

No necesitas ejecutar este archivo: los demás scripts lo importan.
"""

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

# ---------------------------------------------------------------
# 1. Rutas (funcionan igual en Windows, Mac y Linux)
# ---------------------------------------------------------------
CARPETA_CODIGO = Path(__file__).resolve().parent
RAIZ = CARPETA_CODIGO.parent
DATOS = RAIZ / "datos"
GRAFICAS = RAIZ / "graficas"
RESULTADOS = RAIZ / "resultados"

ARCHIVO_NACIONAL = DATOS / "Sumaria-2025.csv"          # opcional (si lo bajas del INEI)
ARCHIVO_PUNO_CRUDO = DATOS / "sumaria-2025-puno.csv"   # viene en el repositorio (sin cambios)
ARCHIVO_MODELO = DATOS / "puno_hogares.csv"            # lo crea 01_preparar_datos.py
ARCHIVO_PARTICION = DATOS / "particion.csv"            # lo crea 03_particion_y_linea_base.py

for carpeta in (DATOS, GRAFICAS, RESULTADOS):
    carpeta.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------
# 2. Parámetros del análisis
# ---------------------------------------------------------------
SEMILLA = 42
CODIGO_PUNO = "21"
VARIABLES = ["log_ingreso_pc", "miembros", "perceptores", "rural"]   # X
OBJETIVO = "log_gasto_pc"                                            # y
PRUEBA = 0.20         # 20 % de los hogares se guarda para la evaluación final
N_JOBS = -1           # usa todos los núcleos del procesador en las búsquedas
METRICA = "neg_mean_squared_error"   # sklearn maximiza, por eso el MSE va con signo menos


def crear_cv():
    """Validación interna de las búsquedas: 5 pliegues al azar (siempre los mismos)."""
    return KFold(n_splits=5, shuffle=True, random_state=SEMILLA)


# ---------------------------------------------------------------
# 3. Colores y estilo (los mismos de las diapositivas del curso)
# ---------------------------------------------------------------
TEAL_OSCURO = "#006973"
TEAL_MEDIO = "#408E96"
TEAL_CLARO = "#87B8BD"
NARANJA = "#E09628"
NARANJA_CLARO = "#E5A648"
GRIS_PUNTOS = "#818181"
GRIS_EJES = "#4D4D4D"

# Si una fuente no está instalada, matplotlib usa la siguiente sin mostrar avisos.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Fira Sans", "Segoe UI", "Arial", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRIS_EJES,
    "axes.labelcolor": GRIS_EJES,
    "xtick.color": GRIS_EJES,
    "ytick.color": GRIS_EJES,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 200,
})


def titulo_diapositiva(fig, texto):
    """Título arriba a la izquierda, en verde azulado y con una rayita debajo."""
    fig.text(0.035, 0.93, texto, fontsize=20, fontweight="bold",
             color=TEAL_OSCURO, ha="left", va="center")
    fig.add_artist(plt.Line2D([0.035, 0.115], [0.875, 0.875], color=TEAL_OSCURO, linewidth=2.5))


def mostrar_o_cerrar(fig):
    """En Positron muestra la gráfica en el panel Plots; en una terminal solo la cierra."""
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


def coma(valor, decimales=3):
    """0.242 -> '0,242' (coma decimal)."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def miles(n):
    """1000 -> '1 000'."""
    return f"{n:,}".replace(",", " ")


# ---------------------------------------------------------------
# 4. Carga de datos
# ---------------------------------------------------------------
def cargar_datos():
    if not ARCHIVO_MODELO.exists():
        raise FileNotFoundError(f"No encuentro {ARCHIVO_MODELO}. Ejecuta primero 01_preparar_datos.py")
    return pd.read_csv(ARCHIVO_MODELO, dtype={"CONGLOME": str, "VIVIENDA": str, "HOGAR": str, "UBIGEO": str})


def cargar_particion():
    """Devuelve X_ent, X_pru, y_ent, y_pru según la partición guardada por el script 03."""
    if not ARCHIVO_PARTICION.exists():
        raise FileNotFoundError("Ejecuta primero 03_particion_y_linea_base.py")
    tabla = cargar_datos()
    part = pd.read_csv(ARCHIVO_PARTICION)
    ent = part["conjunto"].to_numpy() == "entrenamiento"
    X = tabla[VARIABLES].to_numpy(dtype=float)
    y = tabla[OBJETIVO].to_numpy()
    return X[ent], X[~ent], y[ent], y[~ent]


def resultados_busqueda(busqueda, nombres):
    """Convierte cv_results_ de una búsqueda en una tabla clara (MSE positivo)."""
    r = busqueda.cv_results_
    tabla = pd.DataFrame({n: np.array(r["param_" + p], dtype=object) for n, p in nombres.items()})
    tabla["mse_validacion"] = -r["mean_test_score"]
    tabla["de_validacion"] = r["std_test_score"]
    if "mean_train_score" in r:
        tabla["mse_entrenamiento"] = -r["mean_train_score"]
    tabla["segundos_ajuste"] = r["mean_fit_time"]
    tabla["puesto"] = r["rank_test_score"]
    return tabla


# ---------------------------------------------------------------
# 5. Los tres modelos (con sus hiperparámetros por defecto)
# ---------------------------------------------------------------
# Los hiperparámetros NO se aprenden de los datos: se eligen antes de entrenar.
# Por eso hay que buscarlos. Los modelos que usan distancias o escalas son un
# Pipeline: el escalado se ajusta solo con los datos de entrenamiento de cada
# pliegue (sin fuga de información).
def modelo_ridge():
    """Regresión polinómica con penalización Ridge.
    Hiperparámetros: grado del polinomio y alpha (fuerza de la penalización)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    return Pipeline([("escalar", StandardScaler()),
                     ("polinomio", PolynomialFeatures(degree=1, include_bias=False)),
                     ("ridge", Ridge(alpha=1.0))])


def modelo_knn():
    """k vecinos más cercanos. Hiperparámetros: k (n_neighbors) y la ponderación."""
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("escalar", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=5))])


def modelo_bosque():
    """Bosque aleatorio. Hiperparámetros: profundidad máxima, hojas mínimas y
    fracción de variables por división (n_estimators fijo en 150)."""
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=150, random_state=SEMILLA, n_jobs=1)


MODELOS = {"Ridge polinómica": modelo_ridge, "KNN": modelo_knn, "Bosque aleatorio": modelo_bosque}


def guardar_json(datos, nombre):
    """Guarda un diccionario en resultados/ (convierte números de numpy)."""
    import json
    def limpiar(v):
        if isinstance(v, np.integer): return int(v)
        if isinstance(v, np.floating): return float(v)
        if isinstance(v, dict): return {k: limpiar(x) for k, x in v.items()}
        return v
    (RESULTADOS / nombre).write_text(json.dumps(limpiar(datos), indent=2, ensure_ascii=False),
                                     encoding="utf-8")


def leer_json(nombre):
    import json
    return json.loads((RESULTADOS / nombre).read_text(encoding="utf-8"))
