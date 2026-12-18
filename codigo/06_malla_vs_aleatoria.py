"""
06_malla_vs_aleatoria.py
------------------------
Paso 6: BÚSQUEDA EN MALLA vs. BÚSQUEDA ALEATORIA con un bosque aleatorio.

  Malla (GridSearchCV): prueba las 32 combinaciones de
     max_depth = 3, 5, 8, sin límite | min_samples_leaf = 1, 5, 10, 20 | max_features = 0,5 o 1
  Aleatoria (RandomizedSearchCV): prueba solo 12 combinaciones sorteadas de rangos amplios
     max_depth de 2 a 15 | min_samples_leaf de 1 a 40 | max_features de 0,3 a 1

Se compara el mejor error, el número de ajustes y el tiempo.
"""

import sys
import time
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

import config as cfg

X_ent, X_pru, y_ent, y_pru = cfg.cargar_particion()
nombres = {"max_depth": "max_depth", "min_samples_leaf": "min_samples_leaf", "max_features": "max_features"}

malla = {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 10, 20], "max_features": [0.5, 1.0]}
distribuciones = {"max_depth": randint(2, 16), "min_samples_leaf": randint(1, 41),
                  "max_features": uniform(0.3, 0.7)}
busquedas = {
    "Malla": GridSearchCV(cfg.modelo_bosque(), malla, cv=cfg.crear_cv(), scoring=cfg.METRICA,
                          n_jobs=cfg.N_JOBS),
    "Aleatoria": RandomizedSearchCV(cfg.modelo_bosque(), distribuciones, n_iter=12, cv=cfg.crear_cv(),
                                    scoring=cfg.METRICA, random_state=cfg.SEMILLA, n_jobs=cfg.N_JOBS),
}
filas, mejores = [], {}
for nombre, b in busquedas.items():
    inicio = time.perf_counter()
    b.fit(X_ent, y_ent)
    seg = time.perf_counter() - inicio
    tabla = cfg.resultados_busqueda(b, nombres)
    tabla.to_csv(cfg.RESULTADOS / f"bosque_{nombre.lower()}.csv", index=False)
    p = b.best_params_
    filas.append({"metodo": nombre, "combinaciones": len(tabla), "ajustes": 5 * len(tabla),
                  "segundos": seg, "mejor_mse": -b.best_score_, "max_depth": p["max_depth"],
                  "min_samples_leaf": p["min_samples_leaf"], "max_features": p["max_features"]})
    mejores[nombre] = (-b.best_score_, p)
    print(f"{nombre:9s}: {len(tabla):2d} combinaciones ({5 * len(tabla)} ajustes) en {seg:5.1f} s"
          f" -> mejor MSE {-b.best_score_:.4f}  {p}")

comp = pd.DataFrame(filas)
comp.to_csv(cfg.RESULTADOS / "malla_vs_aleatoria.csv", index=False)
ganador = min(mejores, key=lambda k: mejores[k][0])
mse, p = mejores[ganador]
cfg.guardar_json({"metodo": ganador, "max_depth": p["max_depth"], "min_samples_leaf": p["min_samples_leaf"],
                  "max_features": p["max_features"], "mse_validacion": mse}, "mejor_bosque.json")
dif = 100 * (comp.loc[1, "mejor_mse"] - comp.loc[0, "mejor_mse"]) / comp.loc[0, "mejor_mse"]
print(f"\nLa búsqueda aleatoria usó {comp.loc[1, 'ajustes']} ajustes en vez de {comp.loc[0, 'ajustes']}"
      f" y su mejor error difiere en {dif:+.1f} %.")
