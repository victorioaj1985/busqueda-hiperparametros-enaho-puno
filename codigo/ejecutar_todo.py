"""
ejecutar_todo.py
----------------
Ejecuta todos los pasos del proyecto, en orden (tarda alrededor de 1 a 2 minutos).
En Positron: abre este archivo y pulsa el botón "Run" (triángulo) arriba a la derecha.
"""

import runpy
import time
from pathlib import Path

try:
    CARPETA = Path(__file__).resolve().parent
except NameError:
    CARPETA = Path.cwd() / "codigo"

PASOS = [
    "01_preparar_datos.py",
    "02_explorar_datos.py",
    "03_particion_y_linea_base.py",
    "04_busqueda_malla_ridge.py",
    "05_busqueda_knn.py",
    "06_malla_vs_aleatoria.py",
    "07_validacion_anidada.py",
    "08_evaluacion_final.py",
    "09_graficas.py",
]

inicio = time.time()
for paso in PASOS:
    print("\n" + "=" * 70 + f"\n  {paso}\n" + "=" * 70)
    runpy.run_path(str(CARPETA / paso), run_name="__main__")
print(f"\nListo. Todo tardó {time.time() - inicio:.0f} segundos.")
print("Revisa las carpetas graficas/ y resultados/.")
