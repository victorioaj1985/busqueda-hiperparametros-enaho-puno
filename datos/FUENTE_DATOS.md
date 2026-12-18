# Fuente de los datos

## Qué base es

| Campo | Valor |
|---|---|
| Encuesta | Encuesta Nacional de Hogares (ENAHO) – Condiciones de Vida y Pobreza, metodología actualizada |
| Institución | Instituto Nacional de Estadística e Informática (INEI), Perú |
| Año | 2025 (periodo anual, enero–diciembre) |
| Módulo | 34 – Sumarias (variables calculadas). Archivo `Sumaria-2025` (8 grupos de gasto) |
| Unidad | Hogar (una fila por hogar) |
| Enlace oficial | https://proyectos.inei.gob.pe/microdatos/ |
| Diccionario oficial | https://proyectos.inei.gob.pe/iinei/srienaho/Descarga/DocumentosMetodologicos/2025-55/20_Diccionario_2025.pdf |

## Por qué esta base

Es la opción **más liviana** de la ENAHO que sirve para el ejercicio: la Sumaria
tiene una sola fila por hogar con el ingreso, el gasto y otras variables del hogar
ya calculadas por el INEI. El archivo nacional tiene 33 702 hogares (unos 23 MB).
Para Puno quedan **1 079 hogares**: 863 para entrenar y buscar hiperparámetros y
216 para la prueba final.

## Copia usada (no es del servidor del INEI)

Desde el entorno donde se preparó este proyecto no se podía entrar a los
servidores del INEI. Por eso el archivo nacional `Sumaria-2025.csv` se tomó de una
**copia pública en GitHub** que lo publicó tal como lo distribuye el INEI:

- Repositorio: https://github.com/russbell456/Inteligencia-Artificial
- Archivo: `Sumaria-2025.csv` (commit `d3d32555d8ebc6674e7d234cc6ab0029293705ea`)
- SHA-256 del archivo nacional: `68f3a13fb87a7adf75be45e2985f912db2e56d524586e4965e8b2675e4f4cfdd`

Para comprobar que la copia es fiel se hicieron tres verificaciones:

1. **Segunda copia independiente**: se comparó con la Sumaria 2025 del repositorio
   https://github.com/DBaldeonM/EST145-datos (commit `4e47c49`). Coinciden los
   33 702 hogares y el 100 % de los valores de MIEPERHO, PERCEPHO, POBREZA,
   DOMINIO y ESTRATO.
2. **Cifras oficiales**: con estos datos, la pobreza monetaria 2025 sale
   **25,7 % en el Perú** y **37,5 % en Puno**, iguales a las publicadas por el INEI
   (mayo de 2026).
3. **Fórmula del INEI**: la variable POBREZA se reproduce en el 100 % de los hogares
   con la regla del INEI: gasto mensual por persona (GASHOG2D / (12 × MIEPERHO))
   menor que la línea de pobreza (LINEA).

## Archivos de esta carpeta

| Archivo | Qué es |
|---|---|
| `sumaria-2025-puno.csv` | Las 1 079 filas de Puno (UBIGEO que empieza en 21), **copiadas sin cambios** del archivo nacional: 161 columnas, separador `;`, decimales con coma, codificación latin-1. SHA-256: `6306258f8dc6dc574a7b3adc942d7ed76c32ae2e47bfd562d57984f6c09c8a23` |
| `puno_hogares.csv` | La base lista para los modelos (la crea `codigo/01_preparar_datos.py`) |
| `particion.csv` | Qué hogares son de entrenamiento (80 %) y de prueba (20 %) (la crea `codigo/03_particion_y_linea_base.py`) |

## Variables que se usan

| Variable | Significado (diccionario del INEI) |
|---|---|
| CONGLOME | Número de conglomerado (grupo de viviendas vecinas) |
| VIVIENDA, HOGAR | Junto con CONGLOME, identifican al hogar |
| UBIGEO | Ubicación geográfica (21xxxx = Puno) |
| ESTRATO | Estrato geográfico (6, 7 y 8 = zona rural) |
| MIEPERHO | Total de miembros del hogar |
| PERCEPHO | Total de perceptores de ingresos del hogar |
| INGHOG2D | Ingreso neto total del hogar (anual, en soles) |
| GASHOG2D | Gasto total bruto del hogar (anual, en soles) |
| LINEA | Línea de pobreza total (mensual, por persona) |
| POBREZA | 1 = pobre extremo, 2 = pobre no extremo, 3 = no pobre |
| FACTOR07 | Factor de expansión (solo se usa para comprobar la pobreza oficial) |

Variables creadas:

- `ingreso_pc` = INGHOG2D / (12 × MIEPERHO) → ingreso neto **mensual por persona**
- `gasto_pc` = GASHOG2D / (12 × MIEPERHO) → gasto total **mensual por persona**
- `log_gasto_pc` = ln(gasto_pc) → **y** (lo que se predice)
- `log_ingreso_pc` = ln(ingreso_pc) → X
- `miembros` = MIEPERHO → X
- `perceptores` = PERCEPHO → X
- `rural` = 1 si ESTRATO es 6, 7 u 8; 0 si no → X

## Cómo descargarla tú mismo del INEI

1. Entra a https://proyectos.inei.gob.pe/microdatos/
2. Elige **Consulta por encuestas**.
3. En *Encuesta* elige **ENAHO Metodología ACTUALIZADA** → *Condiciones de Vida y Pobreza – ENAHO*.
4. En *Año* elige **2025** y en *Periodo* **Anual - Ene-Dic**.
5. Busca el módulo **34 – Sumarias (Variables Calculadas)** y descarga el formato **CSV** (o STATA).
6. Descomprime el `.zip`. Copia el archivo de la sumaria a `datos/` con el nombre
   `Sumaria-2025.csv` (o `Sumaria-2025.dta` si bajaste STATA).
7. Ejecuta `codigo/01_preparar_datos.py`: volverá a extraer las filas de Puno.

Los nombres de los menús pueden cambiar un poco con el tiempo; lo importante es:
ENAHO, año 2025, anual, módulo 34.
