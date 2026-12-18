"""
04_busqueda_malla_ridge.py
--------------------------
Paso 4: BÚSQUEDA EN MALLA (GridSearchCV) para la regresión Ridge polinómica.

Prueba TODAS las combinaciones de:
  - grado del polinomio: 1, 2, 3, 4
  - alpha (penalización): 15 valores entre 0,001 y 10 000 (escala logarítmica)
= 60 combinaciones x 5 pliegues = 300 ajustes.
"""

import sys
import time
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
from sklearn.model_selection import GridSearchCV

import config as cfg

X_ent, X_pru, y_ent, y_pru = cfg.cargar_particion()
malla = {"polinomio__degree": [1, 2, 3, 4], "ridge__alpha": np.logspace(-3, 4, 15)}
busqueda = GridSearchCV(cfg.modelo_ridge(), malla, cv=cfg.crear_cv(), scoring=cfg.METRICA,
                        return_train_score=True, n_jobs=cfg.N_JOBS)
inicio = time.perf_counter()
busqueda.fit(X_ent, y_ent)
segundos = time.perf_counter() - inicio

tabla = cfg.resultados_busqueda(busqueda, {"grado": "polinomio__degree", "alpha": "ridge__alpha"})
tabla.to_csv(cfg.RESULTADOS / "malla_ridge.csv", index=False)
mejor = busqueda.best_params_

# Regla de "un error estándar": el grado más simple cuyo mejor error no supera
# (error del ganador + 1 error estándar del ganador). Solo se informa; no cambia la elección.
ganador = tabla.loc[tabla["mse_validacion"].idxmin()]
error_estandar = ganador["de_validacion"] * np.sqrt(5 / 4) / np.sqrt(5)   # de con n-1, entre raíz de 5
limite = ganador["mse_validacion"] + error_estandar
grado_1ee = int(tabla.loc[tabla["mse_validacion"] <= limite, "grado"].min())

cfg.guardar_json({"grado": mejor["polinomio__degree"], "alpha": mejor["ridge__alpha"],
                  "mse_validacion": -busqueda.best_score_, "combinaciones": len(tabla),
                  "ajustes": 5 * len(tabla), "segundos": segundos,
                  "error_estandar": error_estandar, "grado_regla_1ee": grado_1ee}, "mejor_ridge.json")

print(f"Combinaciones probadas: {len(tabla)} ({5 * len(tabla)} ajustes) en {segundos:.1f} s")
print(f"Mejor: grado {mejor['polinomio__degree']}, alpha = {mejor['ridge__alpha']:.3g}")
print(f"MSE de validación del mejor: {-busqueda.best_score_:.4f}")
print("\nLas 5 mejores combinaciones:")
print(tabla.sort_values("puesto").head(5)[["grado", "alpha", "mse_validacion"]].round(4).to_string(index=False))
print(f"\nRegla de 1 error estándar (límite {limite:.4f}): grado {grado_1ee} (solo informativo)")
