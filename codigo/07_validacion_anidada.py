"""
07_validacion_anidada.py
------------------------
Paso 7: ¿cuánto se equivoca DE VERDAD el modelo ganador?

El mejor error de una búsqueda es un poco OPTIMISTA: se eligió justamente
porque salió bajo en esos pliegues. La validación ANIDADA lo corrige:
  - vuelta de afuera (5 pliegues): separa datos que la búsqueda no ve;
  - vuelta de adentro: hace la búsqueda completa solo con el resto.
Así el error de afuera mide todo el proceso "buscar + entrenar".
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score

import config as cfg

X_ent, X_pru, y_ent, y_pru = cfg.cargar_particion()
afuera = KFold(n_splits=5, shuffle=True, random_state=7)   # pliegues distintos a los de adentro

busquedas = {
    "Ridge polinómica": (GridSearchCV(cfg.modelo_ridge(),
                         {"polinomio__degree": [1, 2, 3, 4], "ridge__alpha": np.logspace(-3, 4, 15)},
                         cv=cfg.crear_cv(), scoring=cfg.METRICA, n_jobs=cfg.N_JOBS), "mejor_ridge.json"),
    "KNN": (GridSearchCV(cfg.modelo_knn(),
            {"knn__n_neighbors": list(range(1, 101)), "knn__weights": ["uniform", "distance"]},
            cv=cfg.crear_cv(), scoring=cfg.METRICA, n_jobs=cfg.N_JOBS), "mejor_knn.json"),
    "Bosque aleatorio": (RandomizedSearchCV(cfg.modelo_bosque(),
                         {"max_depth": randint(2, 16), "min_samples_leaf": randint(1, 41),
                          "max_features": uniform(0.3, 0.7)}, n_iter=12, cv=cfg.crear_cv(),
                         scoring=cfg.METRICA, random_state=cfg.SEMILLA, n_jobs=cfg.N_JOBS), "mejor_bosque.json"),
}
filas = []
for nombre, (busqueda, archivo) in busquedas.items():
    mse_afuera = -cross_val_score(busqueda, X_ent, y_ent, cv=afuera, scoring=cfg.METRICA)
    mse_simple = cfg.leer_json(archivo)["mse_validacion"]
    filas.append({"modelo": nombre, "mse_busqueda_simple": mse_simple,
                  "mse_anidada": mse_afuera.mean(), "de_anidada": mse_afuera.std(),
                  "optimismo_%": 100 * (mse_afuera.mean() - mse_simple) / mse_simple})
    print(f"{nombre:18s}: búsqueda simple {mse_simple:.4f} | anidada {mse_afuera.mean():.4f}"
          f" (± {mse_afuera.std():.4f})")
pd.DataFrame(filas).to_csv(cfg.RESULTADOS / "validacion_anidada.csv", index=False)
print("\nSi la anidada sale más alta, la búsqueda simple era optimista.")
