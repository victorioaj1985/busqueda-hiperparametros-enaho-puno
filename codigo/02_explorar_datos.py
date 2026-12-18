"""
02_explorar_datos.py
--------------------
Paso 2: mirar los datos antes de modelar.
  - Estadísticas descriptivas y correlaciones con el gasto.
  - Nube de puntos gasto vs. ingreso, por zona (graficas/00_datos.png).
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import matplotlib.pyplot as plt

import config as cfg

tabla = cfg.cargar_datos()

desc = tabla[["ingreso_pc", "gasto_pc", "miembros", "perceptores", "rural"]].describe().T.round(2)
desc.to_csv(cfg.RESULTADOS / "descriptivos.csv", encoding="utf-8")
print(desc[["count", "mean", "50%", "min", "max"]].to_string())

corr = tabla[cfg.VARIABLES + [cfg.OBJETIVO]].corr()[cfg.OBJETIVO].drop(cfg.OBJETIVO).round(3)
corr.to_csv(cfg.RESULTADOS / "correlaciones.csv", header=["correlacion_con_log_gasto"], encoding="utf-8")
print("\nCorrelación de cada variable con ln(gasto por persona):")
print(corr.to_string())

g = tabla.groupby("rural")["gasto_pc"].median()
print(f"\nGasto mediano por persona: urbano S/ {g[0]:.0f}, rural S/ {g[1]:.0f}")

fig, ax = plt.subplots(figsize=(9, 5.4))
fig.subplots_adjust(top=0.82, bottom=0.13, left=0.10, right=0.97)
cfg.titulo_diapositiva(fig, "Los datos: 1 079 hogares de Puno")
for valor, color, nombre in [(0, cfg.TEAL_MEDIO, "urbano"), (1, cfg.NARANJA, "rural")]:
    sub = tabla[tabla["rural"] == valor]
    ax.scatter(sub["ingreso_pc"], sub["gasto_pc"], s=11, alpha=0.55, color=color,
               edgecolor="none", label=f"{nombre} ({len(sub)})")
ax.set_xscale("log"); ax.set_yscale("log")
marcas = [50, 100, 200, 500, 1000, 2000, 5000]
ax.set_xticks(marcas, [cfg.miles(m) for m in marcas]); ax.set_yticks(marcas, [cfg.miles(m) for m in marcas])
ax.minorticks_off()
ax.set_xlabel("Ingreso mensual por persona (S/, escala logarítmica)")
ax.set_ylabel("Gasto mensual por persona (S/)")
ax.legend(frameon=False, loc="upper left", markerscale=1.8)
ax.text(0.99, 0.02, "ENAHO 2025 (INEI), Puno", transform=ax.transAxes, ha="right",
        fontsize=9, color=cfg.GRIS_EJES)
fig.savefig(cfg.GRAFICAS / "00_datos.png")
print("\nGráfica guardada en: graficas/00_datos.png")
cfg.mostrar_o_cerrar(fig)
