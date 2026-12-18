"""
05_busqueda_knn.py
------------------
Paso 5: búsqueda en malla para k vecinos más cercanos (KNN).

Hiperparámetros:
  - k (número de vecinos): de 1 a 100
  - ponderación: "uniform" (todos pesan igual) o "distance" (los cercanos pesan más)
= 200 combinaciones x 5 pliegues = 1 000 ajustes.

Se guarda también el error de ENTRENAMIENTO para ver el sobreajuste:
con k = 1 el modelo memoriza; con k muy grande se vuelve demasiado simple.
"""

import sys
import time
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

from sklearn.model_selection import GridSearchCV

import config as cfg

X_ent, X_pru, y_ent, y_pru = cfg.cargar_particion()
malla = {"knn__n_neighbors": list(range(1, 101)), "knn__weights": ["uniform", "distance"]}
busqueda = GridSearchCV(cfg.modelo_knn(), malla, cv=cfg.crear_cv(), scoring=cfg.METRICA,
                        return_train_score=True, n_jobs=cfg.N_JOBS)
inicio = time.perf_counter()
busqueda.fit(X_ent, y_ent)
segundos = time.perf_counter() - inicio

tabla = cfg.resultados_busqueda(busqueda, {"k": "knn__n_neighbors", "ponderacion": "knn__weights"})
tabla.to_csv(cfg.RESULTADOS / "malla_knn.csv", index=False)
mejor = busqueda.best_params_
cfg.guardar_json({"k": mejor["knn__n_neighbors"], "ponderacion": mejor["knn__weights"],
                  "mse_validacion": -busqueda.best_score_, "combinaciones": len(tabla),
                  "ajustes": 5 * len(tabla), "segundos": segundos}, "mejor_knn.json")

print(f"Combinaciones probadas: {len(tabla)} ({5 * len(tabla)} ajustes) en {segundos:.1f} s")
print(f"Mejor: k = {mejor['knn__n_neighbors']}, ponderación = {mejor['knn__weights']}")
print(f"MSE de validación del mejor: {-busqueda.best_score_:.4f}")
uni = tabla[tabla["ponderacion"] == "uniform"].set_index("k")
for k in (1, 5, mejor["knn__n_neighbors"], 100):
    print(f"  k = {k:3d}: entrenamiento {uni.loc[k, 'mse_entrenamiento']:.4f} | "
          f"validación {uni.loc[k, 'mse_validacion']:.4f}")
