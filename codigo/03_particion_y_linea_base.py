"""
03_particion_y_linea_base.py
----------------------------
Paso 3: separar los datos y medir la LÍNEA BASE.

  - 80 % de los hogares para entrenar y buscar hiperparámetros.
  - 20 % se guarda como conjunto de PRUEBA: no se toca hasta el final (script 08).
  - Mide el error de los tres modelos con sus hiperparámetros POR DEFECTO
    (5 pliegues dentro del 80 %). Esa es la línea base que la búsqueda debe mejorar.
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split

import config as cfg

tabla = cfg.cargar_datos()
idx = np.arange(len(tabla))
idx_ent, idx_pru = train_test_split(idx, test_size=cfg.PRUEBA, random_state=cfg.SEMILLA,
                                    stratify=tabla["rural"])   # misma proporción rural/urbano
part = tabla[["CONGLOME", "VIVIENDA", "HOGAR"]].copy()
part["conjunto"] = np.where(np.isin(idx, idx_ent), "entrenamiento", "prueba")
part.to_csv(cfg.ARCHIVO_PARTICION, index=False)
print(f"Entrenamiento: {len(idx_ent)} hogares | Prueba: {len(idx_pru)} hogares (no se tocan)")

X_ent, X_pru, y_ent, y_pru = cfg.cargar_particion()
filas = []
for nombre, crear in cfg.MODELOS.items():
    mse = -cross_val_score(crear(), X_ent, y_ent, cv=cfg.crear_cv(), scoring=cfg.METRICA)
    filas.append({"modelo": nombre, "mse_validacion": mse.mean(), "de_validacion": mse.std()})
    print(f"{nombre:18s} con valores por defecto: MSE = {mse.mean():.4f}")
pd.DataFrame(filas).to_csv(cfg.RESULTADOS / "linea_base.csv", index=False)
print("\nPor defecto: Ridge con grado 1 y alpha = 1; KNN con k = 5;"
      " bosque sin límite de profundidad y hojas de 1 hogar.")
