"""
08_evaluacion_final.py
----------------------
Paso 8: evaluación final con el 20 % de PRUEBA (por primera y única vez).

  - Cada modelo se entrena con todo el 80 %, una vez con los hiperparámetros
    por defecto y otra con los elegidos por la búsqueda.
  - Se mide el error en los hogares de prueba, que nunca se usaron.
  - El modelo final es el que tuvo menor error en la búsqueda (no en la prueba).
  - Se revisa si algún hogar de prueba domina el error (valores fuera de rango).
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

import config as cfg

X_ent, X_pru, y_ent, y_pru = cfg.cargar_particion()
r, k, b = cfg.leer_json("mejor_ridge.json"), cfg.leer_json("mejor_knn.json"), cfg.leer_json("mejor_bosque.json")
ajustados = {
    "Ridge polinómica": (cfg.modelo_ridge().set_params(polinomio__degree=r["grado"], ridge__alpha=r["alpha"]),
                         f"grado {r['grado']}, alpha = {r['alpha']:.3g}", r["mse_validacion"]),
    "KNN": (cfg.modelo_knn().set_params(knn__n_neighbors=k["k"], knn__weights=k["ponderacion"]),
            f"k = {k['k']}, {k['ponderacion']}", k["mse_validacion"]),
    "Bosque aleatorio": (cfg.modelo_bosque().set_params(max_depth=b["max_depth"],
                         min_samples_leaf=b["min_samples_leaf"], max_features=b["max_features"]),
                         f"max_depth = {b['max_depth']}, min_samples_leaf = {b['min_samples_leaf']}, "
                         f"max_features = {b['max_features']:.2f}", b["mse_validacion"]),
}
base = pd.read_csv(cfg.RESULTADOS / "linea_base.csv").set_index("modelo")
filas = []
for nombre, (modelo, texto, mse_cv) in ajustados.items():
    defecto = cfg.MODELOS[nombre]().fit(X_ent, y_ent)
    modelo.fit(X_ent, y_ent)
    p_def, p_aj = defecto.predict(X_pru), modelo.predict(X_pru)
    filas.append({"modelo": nombre, "hiperparametros": texto,
                  "mse_cv_defecto": base.loc[nombre, "mse_validacion"], "mse_cv_ajustado": mse_cv,
                  "mse_prueba_defecto": mean_squared_error(y_pru, p_def),
                  "mse_prueba_ajustado": mean_squared_error(y_pru, p_aj),
                  "r2_prueba_ajustado": r2_score(y_pru, p_aj)})
tabla = pd.DataFrame(filas)
tabla["mejora_cv_%"] = 100 * (tabla["mse_cv_defecto"] - tabla["mse_cv_ajustado"]) / tabla["mse_cv_defecto"]
tabla["mejora_prueba_%"] = 100 * (tabla["mse_prueba_defecto"] - tabla["mse_prueba_ajustado"]) / tabla["mse_prueba_defecto"]
tabla.to_csv(cfg.RESULTADOS / "evaluacion_final.csv", index=False)
print(tabla.drop(columns="hiperparametros").round(4).to_string(index=False))

final = tabla.loc[tabla["mse_cv_ajustado"].idxmin()]

# Diagnóstico: ¿algún hogar de prueba domina el error del modelo final?
modelo_final = ajustados[final["modelo"]][0]
err = (y_pru - modelo_final.predict(X_pru)) ** 2
peor = int(err.argmax())
fila_peor = dict(zip(cfg.VARIABLES, X_pru[peor]))
max_ent = dict(zip(cfg.VARIABLES, X_ent.max(axis=0)))
diag = {"modelo": final["modelo"], "hogar_miembros": int(fila_peor["miembros"]),
        "hogar_perceptores": int(fila_peor["perceptores"]),
        "max_perceptores_entrenamiento": int(max_ent["perceptores"]),
        "max_miembros_entrenamiento": int(max_ent["miembros"]),
        "gasto_real_soles": float(np.exp(y_pru[peor])),
        "gasto_predicho_soles": float(np.exp(modelo_final.predict(X_pru[peor:peor + 1])[0])),
        "parte_del_error_%": float(100 * err[peor] / err.sum()),
        "mse_prueba_sin_ese_hogar": float(np.delete(err, peor).mean())}
cfg.guardar_json(diag, "diagnostico_prueba.json")
print(f"\nDiagnóstico: en la prueba, un hogar con {diag['hogar_miembros']} miembros y "
      f"{diag['hogar_perceptores']} perceptores (en entrenamiento el máximo era "
      f"{diag['max_perceptores_entrenamiento']}) explica el {diag['parte_del_error_%']:.0f} % del error.")
print(f"Gasto real S/ {diag['gasto_real_soles']:.0f} por persona; predicho S/ {diag['gasto_predicho_soles']:.2f}."
      f" Sin ese hogar, el MSE de prueba sería {diag['mse_prueba_sin_ese_hogar']:.4f}.")
anid = pd.read_csv(cfg.RESULTADOS / "validacion_anidada.csv").set_index("modelo")
mvsa = pd.read_csv(cfg.RESULTADOS / "malla_vs_aleatoria.csv").set_index("metodo")
lineas = [
    "RESUMEN - Búsqueda de hiperparámetros con la ENAHO 2025 (Puno)",
    "=" * 62,
    f"Hogares: {len(y_ent) + len(y_pru)} (entrenamiento {len(y_ent)}, prueba {len(y_pru)})",
    "y = ln(gasto mensual por persona); X = ln(ingreso por persona), miembros, perceptores, rural",
    "",
    "Error (MSE) en validación: por defecto -> con búsqueda",
]
for _, f in tabla.iterrows():
    lineas.append(f"  - {f['modelo']}: {f['mse_cv_defecto']:.4f} -> {f['mse_cv_ajustado']:.4f}"
                  f" (mejora {f['mejora_cv_%']:.1f} %)  [{f['hiperparametros']}]")
lineas += ["", "Malla vs. aleatoria (bosque aleatorio):"]
for m, f in mvsa.iterrows():
    lineas.append(f"  - {m}: {int(f['ajustes'])} ajustes, {f['segundos']:.1f} s, mejor MSE {f['mejor_mse']:.4f}")
lineas += ["", "Validación anidada (error honesto de todo el proceso):"]
for m, f in anid.iterrows():
    lineas.append(f"  - {m}: {f['mse_anidada']:.4f} (búsqueda simple {f['mse_busqueda_simple']:.4f})")
lineas += ["", f"Modelo final (menor error en la búsqueda): {final['modelo']} ({final['hiperparametros']})",
           f"  MSE en prueba = {final['mse_prueba_ajustado']:.4f}, R² en prueba = {final['r2_prueba_ajustado']:.3f}",
           f"  Un hogar de prueba con {diag['hogar_perceptores']} perceptores (máximo en entrenamiento: "
           f"{diag['max_perceptores_entrenamiento']}) explica el {diag['parte_del_error_%']:.0f} % de ese error;"
           f" sin él, MSE = {diag['mse_prueba_sin_ese_hogar']:.4f}."]
(cfg.RESULTADOS / "resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
print("\n" + "\n".join(lineas[-4:]))
print("Resumen guardado en resultados/resumen.txt")
