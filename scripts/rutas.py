"""
Rutas del proyecto completo (carpeta "7- Version completa").

Todos los scripts leen y escriben dentro de la carpeta del proyecto, así que se pueden ejecutar desde
cualquier sitio:

    7- Version completa/
        datos_entrada/        muestra_final.csv (Morningstar), factores diarios de Ken French y
                              factor de liquidez de Pástor y Stambaugh
        scripts/              los tres scripts del TFG y este fichero
        resultados/
            datos_limpios/    salida del script 1 (limpieza)
            datos_ml/         salida del script 2 (target y predictores)
            resultados_ml/    salida del script 3 (machine learning)

Para la prueba de robustez sin winsorizar el spread y el premium/discount, ejecutar_todo.py cambia las
carpetas del script 2 y del script 3 con las variables de entorno CARPETA_DATOS_ML y CARPETA_SALIDA.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "datos_entrada"
RESULTADOS = RAIZ / "resultados"

MUESTRA = ENTRADA / "muestra_final.csv"
FF5_DIARIO = ENTRADA / "F-F_Research_Data_5_Factors_2x3_daily.csv"
MOM_DIARIO = ENTRADA / "F-F_Momentum_Factor_daily.csv"
FF5_MENSUAL = ENTRADA / "F-F_Research_Data_5_Factors_2x3.csv"   # opcional: si no está, se componen los diarios
MOM_MENSUAL = ENTRADA / "F-F_Momentum_Factor.csv"               # opcional
LIQUIDEZ = ENTRADA / "liq_pastor_stambaugh.txt"

DATOS_LIMPIOS = RESULTADOS / "datos_limpios"
DATOS_ML = RESULTADOS / os.environ.get("CARPETA_DATOS_ML", "datos_ml")
RESULTADOS_ML = RESULTADOS / os.environ.get("CARPETA_SALIDA", "resultados_ml")
