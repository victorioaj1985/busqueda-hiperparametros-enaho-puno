# Búsqueda de hiperparámetros con datos reales: ENAHO 2025, Puno

Ejemplo práctico del tema **Búsqueda de hiperparámetros** (Ciencia de Datos I)
hecho en Python con datos reales del INEI.

**Pregunta:** si conozco el ingreso por persona, el número de miembros, el número
de perceptores de ingreso y la zona (urbana o rural) de un hogar de Puno, ¿qué tan
bien puedo predecir cuánto gasta por persona? Y sobre todo: **¿cuánto mejora el
modelo si buscamos sus hiperparámetros en lugar de dejar los valores por defecto?**

Se comparan tres modelos y dos formas de buscar:

- **Ridge polinómica:** se busca el grado del polinomio y la fuerza de la penalización (`alpha`).
- **K vecinos más cercanos (KNN):** se busca el número de vecinos `k` y la ponderación.
- **Bosque aleatorio:** se busca la profundidad, el tamaño mínimo de las hojas y la
  fracción de variables, con **búsqueda en malla** (`GridSearchCV`) y con
  **búsqueda aleatoria** (`RandomizedSearchCV`).

---

## ¿Qué es un hiperparámetro?

Un **parámetro** lo aprende el modelo con los datos (por ejemplo, los coeficientes de
una regresión). Un **hiperparámetro** lo eliges tú **antes** de entrenar (por ejemplo,
el grado del polinomio o el número de vecinos). La búsqueda de hiperparámetros
prueba muchas combinaciones y se queda con la que tiene menor error de validación.

Reglas que sigue este proyecto:

1. **Se separa un 20 % de prueba al inicio** y no se toca hasta el final.
2. **Cada combinación se evalúa con 5 pliegues** (K-Fold) dentro del 80 % de entrenamiento.
3. **El escalado va dentro de un `Pipeline`**, para que cada pliegue se escale solo con
   sus propios datos de entrenamiento (sin fuga de información).
4. **La misma semilla (42)** en todos los pasos: los resultados se pueden repetir.

## Datos

- **Fuente:** INEI, ENAHO 2025 (metodología actualizada, anual), módulo 34
  *Sumarias*. Portal: https://proyectos.inei.gob.pe/microdatos/
- **Filas:** 1 079 hogares de Puno (UBIGEO 21xxxx): 465 urbanos y 614 rurales.
- **Variables:**
  - y = ln(gasto total mensual por persona) = ln(GASHOG2D / (12 × MIEPERHO))
  - X = ln(ingreso neto mensual por persona), miembros (MIEPERHO),
    perceptores (PERCEPHO) y rural (ESTRATO 6, 7 u 8)
- **Importante:** el archivo nacional **no se bajó del servidor del INEI**, sino de
  una copia pública en GitHub (`russbell456/Inteligencia-Artificial`). Se verificó
  contra una segunda copia y contra las cifras oficiales (pobreza 2025: Perú 25,7 %,
  Puno 37,5 %; ambas se reproducen exactas). Detalles y pasos para bajarla tú mismo
  del INEI: [`datos/FUENTE_DATOS.md`](datos/FUENTE_DATOS.md).

## Estructura

```
busqueda-hiperparametros-enaho-puno/
├── README.md
├── requirements.txt
├── codigo/
│   ├── config.py                       rutas, colores, modelos y funciones de ayuda
│   ├── 01_preparar_datos.py            limpieza y variables
│   ├── 02_explorar_datos.py            estadísticas y dispersión
│   ├── 03_particion_y_linea_base.py    80 / 20 y error con valores por defecto
│   ├── 04_busqueda_malla_ridge.py      GridSearchCV: grado × alpha
│   ├── 05_busqueda_knn.py              GridSearchCV: k × ponderación
│   ├── 06_malla_vs_aleatoria.py        GridSearchCV vs. RandomizedSearchCV
│   ├── 07_validacion_anidada.py        error honesto de todo el proceso
│   ├── 08_evaluacion_final.py          una sola evaluación en el 20 % de prueba
│   ├── 09_graficas.py                  gráficas 01 a 08
│   └── ejecutar_todo.py                corre todo en orden
├── datos/
│   ├── FUENTE_DATOS.md
│   ├── sumaria-2025-puno.csv           datos originales de Puno (sin cambios)
│   ├── puno_hogares.csv                base lista para los modelos
│   └── particion.csv                   qué hogar es de entrenamiento o de prueba
├── graficas/                           9 gráficas PNG
├── resultados/                         tablas CSV, JSON y resumen.txt
└── informe/                            artículo en LaTeX (main.tex) y PDF
```

## Cómo ejecutarlo

### Opción A: desde el celular, con Google Colab (sin instalar nada)

1. Entra a https://colab.research.google.com con tu cuenta de Google y crea un
   cuaderno nuevo (**Nuevo cuaderno**).
2. En la primera celda escribe y ejecuta (botón ▶):
   ```
   !git clone https://github.com/victorioaj1985/busqueda-hiperparametros-enaho-puno
   %cd busqueda-hiperparametros-enaho-puno
   !python codigo/ejecutar_todo.py
   ```
3. Tarda alrededor de 1 a 2 minutos. Para ver una gráfica, en otra celda:
   ```
   from IPython.display import Image
   Image("graficas/02_mapa_calor_ridge.png")
   ```

Colab ya trae pandas, scikit-learn, scipy y matplotlib.

### Opción B: en una computadora, con Positron

1. Instala Python 3.11 o 3.12 desde https://www.python.org (marca *Add python.exe to PATH*).
2. Abre Positron → **File → Open Folder** → elige la carpeta del proyecto.
3. En una terminal: `python -m pip install -r requirements.txt`
4. Abre `codigo/ejecutar_todo.py` y pulsa **▷ Run**.

También puedes correr los scripts uno por uno, en orden (01 → 09).
Los tiempos (segundos) cambian según el equipo; todos los demás números salen iguales.

## Resultados

### 1. Antes y después de la búsqueda

Error cuadrático medio (MSE) de validación con 5 pliegues, en el 80 % de
entrenamiento (863 hogares). Más bajo = mejor.

| Modelo | Valores por defecto | Con búsqueda | Mejora | Mejores hiperparámetros |
|---|---:|---:|---:|---|
| Ridge polinómica | 0,2437 | **0,2306** | 5,4 % | grado 4, alpha = 31,6 |
| KNN | 0,2674 | 0,2391 | 10,6 % | k = 40, ponderación uniforme |
| Bosque aleatorio | 0,2827 | 0,2345 | 17,0 % | max_depth = 5, min_samples_leaf = 1, max_features = 0,5 |

Valores por defecto: Ridge grado 1 y alpha = 1; KNN k = 5; bosque de 150 árboles sin
límite de profundidad, hojas de 1 hogar y todas las variables.

- **Ridge:** 4 grados × 15 valores de alpha = 60 combinaciones (300 ajustes).
- **KNN:** k de 1 a 100 × 2 ponderaciones = 200 combinaciones (1 000 ajustes).
  Con k = 1 el error de entrenamiento es 0 y el de validación 0,463: el modelo memoriza.

### 2. Malla vs. búsqueda aleatoria (bosque aleatorio)

| Método | Combinaciones | Ajustes | Tiempo* | Mejor MSE |
|---|---:|---:|---:|---:|
| Malla (`GridSearchCV`) | 32 | 160 | ≈ 11 s | **0,2345** |
| Aleatoria (`RandomizedSearchCV`) | 12 | 60 | ≈ 3,5 s | 0,2365 |

\* En el equipo donde se ejecutó; en otro equipo cambia.

La búsqueda aleatoria hizo **casi 3 veces menos ajustes** y quedó a solo 0,9 % del
mejor error de la malla.

### 3. Validación anidada

El mejor error de una búsqueda es un poco **optimista**, porque se eligió mirando esos
mismos pliegues. La validación anidada repite toda la búsqueda dentro de 5 pliegues
externos y mide el proceso completo:

| Modelo | Mejor error de la búsqueda | Validación anidada |
|---|---:|---:|
| Ridge polinómica | 0,2306 | 0,2317 |
| KNN | 0,2391 | 0,2430 |
| Bosque aleatorio | 0,2345 | 0,2379 |

El optimismo fue pequeño (entre 0,5 % y 1,7 %).

### 4. Evaluación final en el 20 % de prueba (216 hogares)

| Modelo | MSE prueba, por defecto | MSE prueba, con búsqueda | R² con búsqueda |
|---|---:|---:|---:|
| Ridge polinómica | 0,2604 | **0,4691** | −0,184 |
| KNN | 0,2826 | 0,2580 | 0,349 |
| Bosque aleatorio | 0,2854 | **0,2521** | 0,364 |

**El modelo con menor error en la búsqueda (Ridge, grado 4) falló en la prueba.**
No se cambió nada después de ver este resultado (hacerlo sería hacer trampa con la
prueba). La causa: un hogar de prueba tiene 7 perceptores, más que cualquier hogar de
entrenamiento (máximo 6). El polinomio de grado 4 se "dispara" fuera de ese rango:
predijo S/ 0,29 de gasto por persona cuando el real era S/ 290. **Ese solo hogar explica
el 47 % del error**; sin él, el MSE sería 0,2483. El bosque y KNN, que no extrapolan, sí
mejoraron en la prueba con la búsqueda (11,7 % y 8,7 %).

### Gráficas

| Archivo | Qué muestra |
|---|---|
| `00_datos.png` | Gasto vs. ingreso por persona, urbano y rural |
| `01_antes_y_despues.png` | Error por defecto vs. con búsqueda |
| `02_mapa_calor_ridge.png` | Malla de 60 combinaciones grado × alpha |
| `03_curva_knn.png` | Error de entrenamiento y validación según k |
| `04_malla_vs_aleatoria.png` | Combinaciones probadas por cada búsqueda |
| `05_costo_vs_resultado.png` | Ajustes, tiempo y mejor error |
| `06_validacion_anidada.png` | Búsqueda simple vs. anidada |
| `07_evaluacion_prueba.png` | Error en el 20 % de prueba |
| `08_flujo_busqueda.png` | El proceso completo en 5 pasos |

![Antes y después](graficas/01_antes_y_despues.png)
![Malla Ridge](graficas/02_mapa_calor_ridge.png)
![Curva KNN](graficas/03_curva_knn.png)
![Malla vs aleatoria](graficas/04_malla_vs_aleatoria.png)
![Prueba](graficas/07_evaluacion_prueba.png)

## Interpretación en palabras sencillas

- **Buscar hiperparámetros sí ayuda:** los tres modelos bajaron su error de validación.
  El que más ganó fue el bosque aleatorio (17 %), porque sus valores por defecto
  (árboles sin límite) sobreajustan.
- **Los valores por defecto no son los mejores para estos datos:** KNN con k = 5 usa muy
  pocos vecinos; con k = 40 el error baja 10,6 %.
- **La búsqueda aleatoria es una buena opción** cuando hay muchos hiperparámetros:
  llega a casi el mismo error con mucho menos costo.
- **El mejor error de la búsqueda es algo optimista;** la validación anidada da una
  cifra más honesta.
- **La búsqueda optimiza el error promedio, no la seguridad del modelo.** Elegir solo por
  el menor error llevó a un polinomio de grado 4, que es peligroso con hogares fuera del
  rango visto. Las diferencias en la búsqueda eran pequeñas: el grado 2 tuvo 0,2339 y
  el bosque 0,2345, frente a 0,2306 del grado 4. La *regla de un error estándar*
  (elegir lo más simple que no sea claramente peor) habría elegido el **grado 2**.
  Cuando las diferencias son tan pequeñas, conviene preferir el modelo más simple o más estable.
- **Por eso existe el conjunto de prueba:** es la única cifra que no se usó para decidir nada.

## Limitaciones

1. Cuatro variables explican poco más de un tercio de la variación del gasto (R² ≈ 0,36 en la prueba).
2. Ingreso y gasto vienen de la misma encuesta y tienen error de medición.
3. El espacio de búsqueda lo eligió el analista; otro espacio puede dar otro ganador.
4. Con 863 hogares, las diferencias entre los modelos ajustados (menos de 0,01) son más
   pequeñas que la variación del error entre pliegues (desviación estándar ≈ 0,02 a 0,03).
5. No se usan los factores de expansión: los resultados describen la muestra, no son
   estimaciones oficiales para toda la población de Puno.
6. Un año y un departamento: no se sabe si sirve para otros años o regiones.
7. La copia de los datos no se bajó directamente del INEI (ver `datos/FUENTE_DATOS.md`).

## Créditos

Datos: Instituto Nacional de Estadística e Informática (INEI), ENAHO 2025.
Código: Python (pandas, scikit-learn, scipy, matplotlib).
