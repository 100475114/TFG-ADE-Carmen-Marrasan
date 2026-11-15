# TFG – Predicción y selección de ETFs activos con machine learning

Proyecto completo: limpieza de la muestra, construcción del target y de los predictores y machine learning,
desde una sola carpeta. Réplica de DeMiguel, Gil-Bazo, Nogales y Santos (2023, JFE) adaptada a ETFs activos de
renta variable estadounidense y a frecuencia mensual.

La explicación completa de todo lo hecho, las decisiones y los resultados está en el documento
«TFG ETFs activos: memoria completa del proyecto».

## Cómo ejecutarlo

1. Instalar Python 3.10 o posterior.
2. Instalar los paquetes (una sola vez), desde esta carpeta:

       pip install -r requirements.txt

3. Ejecutar las tres etapas en orden (unas 2 horas; la limpieza y las variables tardan unos 2 minutos):

       python ejecutar_todo.py

Otras opciones:

    python ejecutar_todo.py limpieza                 # solo la etapa 1
    python ejecutar_todo.py variables ml             # etapas 2 y 3
    python ejecutar_todo.py ml --prueba 2            # prueba rápida del machine learning (2 meses)
    python ejecutar_todo.py --robustez-sin-winsorizar  # robustez: bloque ETF sin winsorizar (después de la ejecución normal)
    python ejecutar_todo.py --robustez-diseno        # resto de pruebas de robustez del diseño (unas 4 horas, después
                                                     # de la ejecución normal): trimestral, target sin la media del mes,
                                                     # target winsorizado, universo sin Sector Equity, ordenaciones
                                                     # simples, costes de negociación y contrastes estadísticos
    python ejecutar_todo.py --pruebas-tutoria        # pruebas de la tutoría del 6-11-2026 (unas 2 horas, después
                                                     # de la ejecución normal): alpha y betas sin t-stat, random
                                                     # forest con 1.000 árboles, gradient boosting con profundidad
                                                     # 2 y con interacciones rendimiento x actividad
    python ejecutar_todo.py --pruebas-tutoria-2      # pruebas de la tutoría del 13-11-2026 (unas 2 horas, después
                                                     # de la ejecución normal): modelo con 5 variables, target en
                                                     # alpha bruto y, en la evaluación, método 2 con rentabilidades
                                                     # diarias, persistencia del alpha y aprendizaje por año
    python ejecutar_todo.py --todo-completo          # TODO desde cero con los mismos datos: etapas, pruebas de las
                                                     # dos tutorías y todas las pruebas de robustez (unas 11-12 horas)
    python scripts/machine_learning.py evaluar       # solo la evaluación (minutos): rehace las tablas con las
                                                     # predicciones que ya existan

## Estructura

| Carpeta o fichero | Contenido |
| --- | --- |
| `ejecutar_todo.py` | Ejecuta las etapas en orden; comprueba antes los datos de entrada y los paquetes |
| `datos_entrada/` | `muestra_final.csv` (Morningstar Direct, 1.057 ETFs), factores diarios de Ken French (FF5 y momentum) y factor de liquidez de Pástor y Stambaugh |
| `scripts/limpieza_muestra.py` | Etapa 1, limpieza (versión 5) → `resultados/datos_limpios/` |
| `scripts/construccion_variables.py` | Etapa 2, target y predictores (versión 10) → `resultados/datos_ml/` |
| `scripts/machine_learning.py` | Etapa 3, modelos, carteras, SHAP y robustez (versión 3) → `resultados/resultados_ml/` |
| `scripts/diagnostico_dimson.py` | Diagnóstico de precios poco actualizados (betas de Dimson) → `resultados/diagnostico_dimson/` |
| `scripts/treeshap.py`, `scripts/treeshap.c` | Valores SHAP exactos para los árboles (si no hay compilador de C, se usa el paquete `shap`) |
| `scripts/rutas.py` | Todas las rutas del proyecto |
| `resultados/` | Salidas de cada etapa, cada una con su informe (`informe_limpieza.md`, `informe_variables.md`, `log_machine_learning.txt`) |

Los parámetros de cada etapa (umbrales, fechas, exclusiones, escenarios) están al principio de cada script, en el
bloque `CONFIGURACIÓN` o `Parámetros`.

## Etapas

1. **Limpieza** (`limpieza_muestra.py`): identificador ISIN, calendario de días hábiles, valores imposibles a dato
   faltante, recortes por fechas (después de la baja, antes de cotizar, historia previa de los ETFs convertidos),
   valores extremos marcados y corregidos según la tutoría, y exclusiones del universo. Resultado: 909 ETFs.
2. **Variables** (`construccion_variables.py`): regresiones FF5+MOM de 12 meses de datos diarios, alpha realizado
   mensual (target = alpha de t+1), las 17 características del paper y 5 propias de ETFs, filtros mensuales de
   elegibilidad, winsorización, estandarización y faltantes a 0. Resultado: 17.042 ETF-mes. Desde la versión 10
   (tutoría del 6-11-2026), el expense ratio y el turnover anuales iguales a 0 son dato faltante, y el panel incluye
   el alpha y las seis betas de la regresión sin t-stat para las pruebas.
3. **Machine learning** (`machine_learning.py todo`): OLS, elastic net, gradient boosting (xgboost, como el
   paper) y random forest con
   ventana expansiva y validación cruzada temporal; tres escenarios (`base`, `cv_5fold`, `con_etf`); carteras del
   10 % superior y benchmarks; tablas 3 a 6 y figuras 1 a 11 del paper, robustez y precisión de las predicciones.
   Desde la versión 3, todas las carteras se evalúan long-only (10 % superior), 10 % inferior y larga-corta
   (rentabilidad del 10 % superior menos la del 10 % inferior cada mes, con un solo alpha para todo el periodo),
   con los cuatro modelos de factores (FF3+MOM, FF5, FF5+MOM y FF5+MOM+LIQ).
