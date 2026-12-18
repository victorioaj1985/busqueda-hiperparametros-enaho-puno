"""
09_graficas.py
--------------
Paso 9: gráficas de la búsqueda de hiperparámetros (estilo de las diapositivas).

  01_antes_y_despues.png       error por defecto vs. con búsqueda (3 modelos)
  02_mapa_calor_ridge.png      malla grado x alpha de la regresión Ridge
  03_curva_knn.png             error de entrenamiento y validación según k
  04_malla_vs_aleatoria.png    combinaciones probadas por cada búsqueda
  05_costo_vs_resultado.png    ajustes, tiempo y mejor error de cada búsqueda
  06_validacion_anidada.png    error de la búsqueda simple vs. anidada
  07_evaluacion_prueba.png     error en el 20 % de prueba
  08_flujo_busqueda.png        el proceso completo
Necesita los resultados de los scripts 03 a 08.
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

import config as cfg
from config import coma

R = cfg.RESULTADOS
FUENTE = "ENAHO 2025 (INEI), Puno."
MAPA = LinearSegmentedColormap.from_list("teal", ["#F4F9FA", cfg.TEAL_CLARO, cfg.TEAL_MEDIO, cfg.TEAL_OSCURO])
MODELOS = ["Ridge polinómica", "KNN", "Bosque aleatorio"]


def guardar(fig, nombre):
    fig.savefig(cfg.GRAFICAS / nombre)
    print(f"Guardada: graficas/{nombre}")
    cfg.mostrar_o_cerrar(fig)


def nota(fig, texto, y=0.025):
    fig.text(0.035, y, texto, fontsize=8.5, color=cfg.GRIS_EJES)


def barras_pareadas(ax, a, b, etiquetas, nombres, colores, fmt=3, ymax=None):
    x = np.arange(len(etiquetas)); w = 0.36
    for desp, vals, nom, col in [(-w / 2, a, nombres[0], colores[0]), (w / 2, b, nombres[1], colores[1])]:
        ax.bar(x + desp, vals, width=w, color=col, edgecolor="white", label=nom, zorder=2)
        for xi, v in zip(x + desp, vals):
            ax.text(xi, v + (ymax or max(max(a), max(b))) * 0.015, coma(v, fmt), ha="center",
                    fontsize=10, color=cfg.GRIS_EJES)
    ax.set_xticks(x, etiquetas, fontsize=11)
    ax.legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)


# =================================================================
# 01. Antes y después de la búsqueda
# =================================================================
ev = pd.read_csv(R / "evaluacion_final.csv").set_index("modelo").loc[MODELOS]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(top=0.76, bottom=0.16, left=0.09, right=0.97)
cfg.titulo_diapositiva(fig, "Antes y después de la búsqueda")
barras_pareadas(ax, ev["mse_cv_defecto"], ev["mse_cv_ajustado"], MODELOS,
                ["valores por defecto", "con búsqueda"], [cfg.GRIS_PUNTOS, cfg.TEAL_OSCURO])
for i, (_, f) in enumerate(ev.iterrows()):
    ax.text(i + 0.18, f["mse_cv_ajustado"] + 0.03, f"−{f['mejora_cv_%']:.0f} %", ha="center",
            fontsize=14, fontweight="bold", color=cfg.NARANJA)
ax.set_ylim(0, 0.33)
ax.set_ylabel("MSE de validación (5 pliegues)", fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 2)))
nota(fig, f"Error en el 80 % de entrenamiento; más bajo es mejor. {FUENTE}")
guardar(fig, "01_antes_y_despues.png")

# =================================================================
# 02. Mapa de calor de la malla Ridge
# =================================================================
mr = pd.read_csv(R / "malla_ridge.csv")
mejor_r = cfg.leer_json("mejor_ridge.json")
grados = sorted(mr["grado"].unique()); alphas = sorted(mr["alpha"].unique())
M = mr.pivot(index="grado", columns="alpha", values="mse_validacion").loc[grados, alphas].to_numpy()
fig, ax = plt.subplots(figsize=(11, 5.4))
fig.subplots_adjust(top=0.80, bottom=0.22, left=0.08, right=0.97)
cfg.titulo_diapositiva(fig, "Búsqueda en malla: Ridge polinómica")
vmin, vmax = M.min(), np.percentile(M, 85)
im = ax.imshow(M, cmap=MAPA.reversed(), vmin=vmin, vmax=vmax, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]; oscuro = (v - vmin) / (vmax - vmin) < 0.45
        ax.text(j, i, coma(v, 3), ha="center", va="center", fontsize=7.5,
                color="white" if oscuro else cfg.GRIS_EJES)
bi = grados.index(mejor_r["grado"])
bj = int(np.argmin(np.abs(np.array(alphas) - mejor_r["alpha"])))   # el alpha más cercano
ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor=cfg.NARANJA, linewidth=3))
ax.set_yticks(range(len(grados)), [f"grado {g}" for g in grados], fontsize=11)
def fmt_alpha(a):
    if a >= 100: return cfg.miles(int(round(a)))
    if a >= 1: return coma(a, 1)
    return f"{a:.3g}".replace(".", ",")
ax.set_xticks(range(len(alphas)), [fmt_alpha(a) for a in alphas], fontsize=8.5, rotation=45)
ax.set_xlabel("alpha (fuerza de la penalización)", fontsize=11)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("MSE de validación", fontsize=9); cb.ax.tick_params(labelsize=8)
cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 3)))
nota(fig, f"60 combinaciones × 5 pliegues = 300 ajustes. Recuadro naranja: la mejor (grado {mejor_r['grado']}, "
     f"alpha = {coma(mejor_r['alpha'], 1)}). {FUENTE}")
guardar(fig, "02_mapa_calor_ridge.png")

# =================================================================
# 03. Curva de KNN según k
# =================================================================
mk = pd.read_csv(R / "malla_knn.csv")
mejor_k = cfg.leer_json("mejor_knn.json")
u = mk[mk["ponderacion"] == "uniform"].sort_values("k")
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(top=0.80, bottom=0.15, left=0.09, right=0.84)
cfg.titulo_diapositiva(fig, "Búsqueda del número de vecinos k")
ax.plot(u["k"], u["mse_validacion"], color=cfg.NARANJA, linewidth=2.2)
ax.plot(u["k"], u["mse_entrenamiento"], color=cfg.TEAL_OSCURO, linewidth=2.2)
yb = u.loc[u["k"] == mejor_k["k"], "mse_validacion"].item()
ax.plot(mejor_k["k"], yb, marker="o", markersize=16, markerfacecolor="none",
        markeredgecolor=cfg.TEAL_OSCURO, markeredgewidth=2.2)
ax.annotate(f"mejor: k = {mejor_k['k']}\nMSE = {coma(yb)}", xy=(mejor_k["k"], yb + 0.012),
            xytext=(mejor_k["k"] + 6, yb + 0.09), color=cfg.TEAL_OSCURO, fontsize=10.5,
            arrowprops=dict(arrowstyle="->", color=cfg.TEAL_OSCURO))
ax.text(101.5, u["mse_validacion"].iloc[-1], "validación", color=cfg.NARANJA, fontsize=12,
        fontweight="bold", va="center")
ax.text(101.5, u["mse_entrenamiento"].iloc[-1] - 0.012, "entrenamiento", color=cfg.TEAL_OSCURO,
        fontsize=12, fontweight="bold", va="center")
ax.annotate("k = 1 memoriza:\nsobreajuste", xy=(1.5, 0.43), xytext=(10, 0.42), fontsize=10,
            color=cfg.GRIS_EJES, arrowprops=dict(arrowstyle="->", color=cfg.GRIS_EJES))
ax.set_xlim(0, 100); ax.set_ylim(-0.01, 0.48)
ax.set_xlabel("k (número de vecinos)", fontsize=11)
ax.set_ylabel("MSE", fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 2)))
nota(fig, f"Ponderación uniforme; 5 pliegues en el 80 % de entrenamiento. {FUENTE}")
guardar(fig, "03_curva_knn.png")

# =================================================================
# 04. Malla vs aleatoria: combinaciones probadas
# =================================================================
bm = pd.read_csv(R / "bosque_malla.csv"); ba = pd.read_csv(R / "bosque_aleatoria.csv")
comp = pd.read_csv(R / "malla_vs_aleatoria.csv").set_index("metodo")
for t in (bm, ba):
    t["prof"] = pd.to_numeric(t["max_depth"], errors="coerce").fillna(16)
fig, ejes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
fig.subplots_adjust(top=0.74, bottom=0.15, left=0.07, right=0.90, wspace=0.08)
cfg.titulo_diapositiva(fig, "Malla vs. búsqueda aleatoria")
todos = pd.concat([bm["mse_validacion"], ba["mse_validacion"]])
vmin, vmax = todos.min(), np.percentile(todos, 90)
for ax, t, met in [(ejes[0], bm, "Malla"), (ejes[1], ba, "Aleatoria")]:
    desp = np.where(t["max_features"].astype(float) > 0.75, 0.35, -0.35) if met == "Malla" else 0
    sc = ax.scatter(t["min_samples_leaf"] + desp, t["prof"], c=t["mse_validacion"], cmap=MAPA.reversed(),
                    vmin=vmin, vmax=vmax, s=120, edgecolor="white", linewidth=1, zorder=3)
    b = t.loc[t["mse_validacion"].idxmin()]
    db = (0.35 if float(b["max_features"]) > 0.75 else -0.35) if met == "Malla" else 0
    ax.plot(b["min_samples_leaf"] + db, b["prof"], marker="o", markersize=20, markerfacecolor="none",
            markeredgecolor=cfg.NARANJA, markeredgewidth=2.5, zorder=4)
    f = comp.loc[met]
    ax.set_title(f"{met}: {int(f['combinaciones'])} combinaciones\n", fontsize=13, fontweight="bold",
                 color=cfg.TEAL_OSCURO)
    ax.text(0.5, 1.02, f"{int(f['ajustes'])} ajustes · {coma(f['segundos'], 1)} s · mejor MSE {coma(f['mejor_mse'], 4)}",
            transform=ax.transAxes, ha="center", fontsize=10, color=cfg.GRIS_EJES)
    ax.set_xlabel("min_samples_leaf (hogares mínimos por hoja)", fontsize=10)
    ax.set_xlim(-2, 42); ax.grid(color="#EEEEEE", zorder=0)
ejes[0].set_ylabel("max_depth (profundidad máxima)", fontsize=10)
ejes[0].set_yticks([2, 4, 6, 8, 10, 12, 14, 16], ["2", "4", "6", "8", "10", "12", "14", "sin\nlímite"])
cax = fig.add_axes([0.915, 0.15, 0.015, 0.59])
cb = fig.colorbar(sc, cax=cax); cb.set_label("MSE de validación", fontsize=9); cb.ax.tick_params(labelsize=8)
cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 3)))
nota(fig, f"Bosque aleatorio de 150 árboles. Círculo naranja: la mejor combinación. Tiempos en el equipo donde se ejecutó. {FUENTE}")
guardar(fig, "04_malla_vs_aleatoria.png")

# =================================================================
# 05. Costo vs resultado
# =================================================================
fig, ejes = plt.subplots(1, 3, figsize=(12, 5.0))
fig.subplots_adjust(top=0.74, bottom=0.12, left=0.04, right=0.98, wspace=0.25)
cfg.titulo_diapositiva(fig, "¿Cuánto cuesta cada búsqueda?")
for ax, col, tit, fmt in [(ejes[0], "ajustes", "Ajustes del modelo", 0), (ejes[1], "segundos", "Tiempo (segundos)", 1),
                          (ejes[2], "mejor_mse", "Mejor MSE", 4)]:
    v = comp[col].to_numpy()
    ax.bar([0, 1], v, width=0.55, color=[cfg.TEAL_OSCURO, cfg.NARANJA], zorder=2)
    for i, x in enumerate(v):
        ax.text(i, x * 1.02, cfg.miles(int(x)) if fmt == 0 else coma(x, fmt), ha="center", fontsize=12,
                fontweight="bold", color=cfg.GRIS_EJES)
    ax.set_xticks([0, 1], ["Malla", "Aleatoria"], fontsize=11)
    ax.set_title(tit, fontsize=12, color=cfg.TEAL_OSCURO, fontweight="bold")
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_ylim(0, v.max() * 1.18)
nota(fig, "La búsqueda aleatoria hizo menos ajustes y llegó a un error casi igual. "
          "Las barras del mejor MSE empiezan en cero: la diferencia es pequeña.", y=0.02)
guardar(fig, "05_costo_vs_resultado.png")

# =================================================================
# 06. Validación anidada
# =================================================================
an = pd.read_csv(R / "validacion_anidada.csv").set_index("modelo").loc[MODELOS]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(top=0.76, bottom=0.16, left=0.09, right=0.97)
cfg.titulo_diapositiva(fig, "¿Es optimista el mejor error?")
barras_pareadas(ax, an["mse_busqueda_simple"], an["mse_anidada"], MODELOS,
                ["mejor error de la búsqueda", "validación anidada"], [cfg.TEAL_MEDIO, cfg.NARANJA], fmt=4,
                ymax=0.30)
ax.set_ylim(0, 0.30)
ax.set_ylabel("MSE", fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 2)))
nota(fig, f"La anidada repite toda la búsqueda dentro de 5 pliegues externos: mide el proceso completo. {FUENTE}")
guardar(fig, "06_validacion_anidada.png")

# =================================================================
# 07. Evaluación final en la prueba
# =================================================================
dg = cfg.leer_json("diagnostico_prueba.json")
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(top=0.76, bottom=0.16, left=0.09, right=0.97)
cfg.titulo_diapositiva(fig, "Evaluación final: 20 % de prueba")
barras_pareadas(ax, ev["mse_prueba_defecto"], ev["mse_prueba_ajustado"], MODELOS,
                ["valores por defecto", "con búsqueda"], [cfg.GRIS_PUNTOS, cfg.TEAL_OSCURO], ymax=0.5)
ax.set_ylim(0, 0.56)
ax.set_ylabel("MSE en hogares de prueba", fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 2)))
i = MODELOS.index(dg["modelo"])
ax.annotate(f"1 hogar con {dg['hogar_perceptores']} perceptores\n(máximo visto: {dg['max_perceptores_entrenamiento']})"
            f" explica el {dg['parte_del_error_%']:.0f} %\nde este error",
            xy=(i + 0.2, ev.loc[dg["modelo"], "mse_prueba_ajustado"]), xytext=(i + 0.62, 0.45),
            fontsize=10, color=cfg.NARANJA, arrowprops=dict(arrowstyle="->", color=cfg.NARANJA))
nota(fig, f"216 hogares que no se usaron en ninguna búsqueda. {FUENTE}")
guardar(fig, "07_evaluacion_prueba.png")

# =================================================================
# 08. Flujo completo
# =================================================================
fig, ax = plt.subplots(figsize=(12, 4.8))
fig.subplots_adjust(top=0.84, bottom=0.03, left=0.02, right=0.98)
cfg.titulo_diapositiva(fig, "El proceso completo")
ax.set_xlim(0, 12); ax.set_ylim(0, 4); ax.axis("off")
cy = 2.4
ax.add_patch(plt.Rectangle((0.3, cy - 0.2), 2.0, 0.42, color="#C8C8C8"))
ax.add_patch(plt.Rectangle((3.0, cy - 0.2), 1.6, 0.42, color=cfg.TEAL_MEDIO))
ax.add_patch(plt.Rectangle((4.6, cy - 0.2), 0.4, 0.42, color=cfg.NARANJA_CLARO))
for i in range(4):
    for j in range(5):
        ax.add_patch(plt.Rectangle((5.75 + j * 0.3, cy + 0.5 - i * 0.32), 0.27, 0.26,
                                   color=cfg.NARANJA_CLARO if (i + j) % 5 == 0 else cfg.TEAL_MEDIO))
ax.add_patch(FancyBboxPatch((8.0, cy - 0.45), 1.5, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                            facecolor="#F4F9FA", edgecolor=cfg.TEAL_OSCURO, linewidth=1.5))
ax.text(8.75, cy, "mejores\nhiperpar.", ha="center", va="center", fontsize=10, color=cfg.TEAL_OSCURO,
        fontweight="bold")
ax.add_patch(plt.Rectangle((10.1, cy - 0.2), 1.6, 0.42, color=cfg.TEAL_MEDIO))
for xa, xb in [(2.35, 2.9), (5.1, 5.65), (7.35, 7.9), (9.55, 10.0)]:
    ax.annotate("", xy=(xb, cy), xytext=(xa, cy), arrowprops=dict(arrowstyle="->", color=cfg.GRIS_EJES))
pasos = [(1.3, "datos", "1 079 hogares"), (4.0, "separar 80 / 20", "prueba guardada"),
         (6.4, "buscar con 5 pliegues", "malla o aleatoria"), (8.75, "elegir", "menor error"),
         (10.9, "reentrenar y probar", "una sola vez")]
for i, (xc, t1, t2) in enumerate(pasos, start=1):
    ax.add_patch(plt.Circle((xc, 1.05), 0.2, color=cfg.TEAL_OSCURO))
    ax.text(xc, 1.05, str(i), ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    ax.text(xc, 0.55, t1, ha="center", fontsize=11, fontweight="bold", color=cfg.TEAL_OSCURO)
    ax.text(xc, 0.15, t2, ha="center", fontsize=9.5, color=cfg.GRIS_EJES)
guardar(fig, "08_flujo_busqueda.png")
