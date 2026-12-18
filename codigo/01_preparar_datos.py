"""
01_preparar_datos.py
--------------------
Paso 1: obtener y limpiar los datos.

  a) Si tienes el archivo NACIONAL de la Sumaria 2025 del INEI en
     datos/Sumaria-2025.csv (o .dta), extrae los hogares de Puno.
     (Si no lo tienes, el repositorio ya trae datos/sumaria-2025-puno.csv.)
  b) Crea las variables del modelo y guarda datos/puno_hogares.csv:
       y  = log_gasto_pc    ln(gasto mensual por persona)
       X  = log_ingreso_pc  ln(ingreso mensual por persona)
            miembros        número de miembros del hogar
            perceptores     número de personas que reciben ingresos
            rural           1 si el hogar está en zona rural (estrato 6 a 8)
  c) Comprueba los datos: llaves únicas y pobreza de Puno = 37,5 % (cifra del INEI).
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
import pandas as pd

import config as cfg


def detectar_formato_csv(ruta):
    for codificacion in ("utf-8", "latin-1"):
        try:
            with open(ruta, encoding=codificacion) as f:
                cabecera = f.readline()
            break
        except UnicodeDecodeError:
            continue
    separador = ";" if cabecera.count(";") > cabecera.count(",") else ","
    return codificacion, separador, ("," if separador == ";" else ".")


def leer_sumaria(ruta):
    ruta = Path(ruta)
    if ruta.suffix.lower() == ".dta":
        tabla = pd.read_stata(ruta, convert_categoricals=False)
    else:
        codificacion, separador, decimal = detectar_formato_csv(ruta)
        tabla = pd.read_csv(ruta, sep=separador, decimal=decimal, encoding=codificacion, dtype=str)
    tabla.columns = [c.upper() for c in tabla.columns]
    for col in ("CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO"):
        tabla[col] = tabla[col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    tabla["UBIGEO"] = tabla["UBIGEO"].str.zfill(6)
    return tabla


def extraer_puno_del_archivo_nacional():
    nacional = cfg.ARCHIVO_NACIONAL
    if not nacional.exists() and nacional.with_suffix(".dta").exists():
        nacional = nacional.with_suffix(".dta")
    if not nacional.exists():
        print("No hay archivo nacional en datos/ -> uso el archivo de Puno del repositorio.")
        return
    if nacional.suffix.lower() == ".csv":
        codificacion, separador, _ = detectar_formato_csv(nacional)
        with open(nacional, encoding=codificacion, newline="") as f:
            lineas = f.read().splitlines(keepends=True)
        nombres = [c.strip().strip('"').upper() for c in lineas[0].split(separador)]
        pos = nombres.index("UBIGEO")
        puno = [l for l in lineas[1:]
                if l.split(separador)[pos].strip().strip('"').zfill(6).startswith(cfg.CODIGO_PUNO)]
        with open(cfg.ARCHIVO_PUNO_CRUDO, "w", encoding=codificacion, newline="") as f:
            f.write(lineas[0]); f.writelines(puno)
        print(f"Archivo nacional: {len(lineas) - 1:,} hogares. Puno: {len(puno):,}")
    else:
        tabla = leer_sumaria(nacional)
        puno = tabla[tabla["UBIGEO"].str.startswith(cfg.CODIGO_PUNO)]
        puno.to_csv(cfg.ARCHIVO_PUNO_CRUDO, sep=";", decimal=",", index=False, encoding="latin-1")
        print(f"Archivo nacional: {len(tabla):,} hogares. Puno: {len(puno):,}")


extraer_puno_del_archivo_nacional()
crudo = leer_sumaria(cfg.ARCHIVO_PUNO_CRUDO)
print(f"Archivo de Puno: {len(crudo):,} filas y {crudo.shape[1]} columnas")

columnas = ["CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO", "ESTRATO", "MIEPERHO", "PERCEPHO",
            "INGHOG2D", "GASHOG2D", "LINEA", "POBREZA", "FACTOR07"]
base = crudo[columnas].copy()
for col in columnas[4:]:
    base[col] = pd.to_numeric(base[col].astype(str).str.replace(",", "."), errors="coerce")

assert not base.duplicated(["CONGLOME", "VIVIENDA", "HOGAR"]).any(), "Hay hogares repetidos"
assert base[columnas].notna().all().all(), "Hay valores vacíos"

peso = base["FACTOR07"] * base["MIEPERHO"]
pobreza = (peso * (base["POBREZA"] <= 2)).sum() / peso.sum()
print(f"Pobreza monetaria en Puno 2025 (calculada): {100 * pobreza:.1f} %  (INEI: 37,5 %)")

# Variables del modelo (todo mensual y por persona, como mide el INEI)
base["ingreso_pc"] = base["INGHOG2D"] / (12 * base["MIEPERHO"])
base["gasto_pc"] = base["GASHOG2D"] / (12 * base["MIEPERHO"])
validos = (base["ingreso_pc"] > 0) & (base["gasto_pc"] > 0)
print(f"Hogares con ingreso o gasto <= 0 (se eliminan): {(~validos).sum()}")
base = base[validos].copy()
base["log_ingreso_pc"] = np.log(base["ingreso_pc"])
base["log_gasto_pc"] = np.log(base["gasto_pc"])
base["miembros"] = base["MIEPERHO"].astype(int)
base["perceptores"] = base["PERCEPHO"].astype(int)
base["rural"] = (base["ESTRATO"] >= 6).astype(int)     # estratos 6, 7 y 8 = zona rural

base.to_csv(cfg.ARCHIVO_MODELO, index=False, encoding="utf-8")
print(f"\nBase lista: {len(base):,} hogares, {base['CONGLOME'].nunique()} conglomerados")
print(f"Hogares rurales: {base['rural'].sum()} ({100 * base['rural'].mean():.1f} %)")
print(f"Guardada en: {cfg.ARCHIVO_MODELO.relative_to(cfg.RAIZ)}")
