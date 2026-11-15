"""
TFG – Predicción y selección de ETFs activos con machine learning
Proyecto completo: limpieza -> construcción de variables -> machine learning, desde una sola carpeta.

Uso (desde esta carpeta, o con la ruta completa del fichero):

    python ejecutar_todo.py                         # las tres etapas, en orden (unas 2 horas)
    python ejecutar_todo.py limpieza                # solo la etapa 1
    python ejecutar_todo.py variables ml            # etapas 2 y 3 (usa la salida ya generada de la 1)
    python ejecutar_todo.py ml --prueba 2           # prueba rápida: machine learning con 2 meses fuera de muestra
    python ejecutar_todo.py --robustez-sin-winsorizar
        # robustez: spread y premium/discount SIN winsorizar. Rehace el script 2 en resultados/datos_ml_sin_winsorizar
        # y el escenario con variables de ETFs en resultados/resultados_ml_sin_winsorizar. El escenario base y el
        # five-fold no usan esas variables, así que se reutilizan sus predicciones (hay que haber ejecutado antes
        # la etapa ml normal).
    python ejecutar_todo.py --robustez-diseno
        # pruebas de robustez del diseño (secciones 11.3, 13 y 13.1), después de la ejecución normal:
        #   horizonte trimestral, target sin la media del mes, target winsorizado (solo en el entrenamiento) y
        #   universo sin Sector Equity (este rehace el script 2 en resultados/datos_ml_sin_sectoriales y el
        #   escenario base en resultados/resultados_ml_sin_sectoriales). Al final repite la evaluación, que añade
        #   las ordenaciones simples, los costes de negociación (DMRI menos medio spread), el contraste frente al
        #   alpha del paper y los contrastes de Diebold-Mariano y Clark-West de las predicciones. Unas 4 horas.
    python ejecutar_todo.py --pruebas-tutoria
        # pruebas de la tutoría del 6-11-2026, después de la ejecución normal: alpha sin t-stat y t-stats de las
        # betas; alpha y betas sin t-stat; random forest con 1.000 árboles; gradient boosting con profundidad 2; y
        # con profundidad 2 e interacciones solo entre rendimiento y actividad. Al final repite la evaluación.
        # Unas 2 horas.
    python ejecutar_todo.py --pruebas-tutoria-2
        # pruebas de la tutoría del 13-11-2026, después de la ejecución normal: modelo con 5 variables (comisión,
        # alpha pasado, value added, R2 y market beta t-stat) y target en alpha bruto (antes de comisiones). Al
        # final repite la evaluación, que añade el método 2 con rentabilidades diarias, la persistencia del alpha,
        # el aprendizaje por año y el alpha neto frente al bruto. Unas 2 horas.
    python ejecutar_todo.py --todo-completo
        # TODO desde cero, en este orden: limpieza, variables, escenarios principales (con SHAP), pruebas de las
        # dos tutorías, robustez sin winsorizar, robustez del diseño y la evaluación final, que lo reúne todo en
        # resultados/resultados_ml/tablas_machine_learning.xlsx. Unas 11-12 horas: se puede dejar de noche.

Etapas:
    1. limpieza   scripts/limpieza_muestra.py       datos_entrada/        -> resultados/datos_limpios/
    2. variables  scripts/construccion_variables.py resultados/datos_limpios/ -> resultados/datos_ml/
    3. ml         scripts/machine_learning.py todo  resultados/datos_ml/  -> resultados/resultados_ml/

Cada etapa deja un informe (.md o log) en su carpeta de resultados. Las carpetas de resultados se crean solas.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
SCRIPTS = RAIZ / "scripts"
ENTRADA = RAIZ / "datos_entrada"
RESULTADOS = RAIZ / "resultados"

ETAPAS = {
    "limpieza": ["limpieza_muestra.py"],
    "variables": ["construccion_variables.py"],
    "ml": ["machine_learning.py", "todo"],
}
ENTRADAS_NECESARIAS = ["muestra_final.csv", "F-F_Research_Data_5_Factors_2x3_daily.csv",
                       "F-F_Momentum_Factor_daily.csv", "liq_pastor_stambaugh.txt"]
PAQUETES = ["numpy", "pandas", "scipy", "sklearn", "xgboost", "joblib", "matplotlib", "openpyxl"]


def comprobar_entorno():
    faltan = [f for f in ENTRADAS_NECESARIAS if not (ENTRADA / f).exists()]
    if faltan:
        sys.exit(f"Faltan ficheros en datos_entrada/: {', '.join(faltan)}")
    sin_instalar = []
    for p in PAQUETES:
        try:
            __import__(p)
        except ImportError:
            sin_instalar.append(p)
    if sin_instalar:
        sys.exit(f"Faltan paquetes de Python: {', '.join(sin_instalar)}. "
                 "Instálalos con: pip install -r requirements.txt")


def ejecutar(etapa, entorno_extra=None, args_extra=None):
    cmd = [sys.executable, str(SCRIPTS / ETAPAS[etapa][0])] + ETAPAS[etapa][1:] + (args_extra or [])
    entorno = dict(os.environ, PYTHONIOENCODING="utf-8", **(entorno_extra or {}))
    t0 = time.time()
    print(f"\n=== Etapa '{etapa}': {' '.join(cmd[1:])} ===", flush=True)
    r = subprocess.run(cmd, cwd=RAIZ, env=entorno)
    if r.returncode != 0:
        sys.exit(f"La etapa '{etapa}' ha fallado (código {r.returncode}).")
    print(f"=== Etapa '{etapa}' terminada en {(time.time() - t0) / 60:.1f} min ===", flush=True)


def robustez_sin_winsorizar(entorno_prueba):
    """Spread, |premium/discount| y su volatilidad sin winsorizar: solo cambia el escenario con variables de ETFs."""
    principal = RESULTADOS / "resultados_ml"
    alt_ml = RESULTADOS / "resultados_ml_sin_winsorizar"
    necesarios = ["predicciones_oos_base.csv.gz", "predicciones_oos_cv_5fold.csv.gz",
                  "validacion_cruzada_base.csv", "validacion_cruzada_cv_5fold.csv"]
    if not all((principal / f).exists() for f in necesarios):
        sys.exit("Antes hay que ejecutar la etapa ml normal (python ejecutar_todo.py ml).")
    entorno = {"WINSORIZAR_ETF": "0", "CARPETA_DATOS_ML": "datos_ml_sin_winsorizar",
               "CARPETA_SALIDA": "resultados_ml_sin_winsorizar", **entorno_prueba}
    ejecutar("variables", entorno)
    alt_ml.mkdir(parents=True, exist_ok=True)
    for f in necesarios:   # el escenario base y el five-fold no usan las variables de ETFs
        shutil.copy2(principal / f, alt_ml / f)
    cmd_ml = ETAPAS["ml"]
    ETAPAS["ml"] = ["machine_learning.py", "entrenar", "con_etf"]
    ejecutar("ml", entorno)
    ETAPAS["ml"] = ["machine_learning.py", "evaluar"]
    ejecutar("ml", entorno)
    ETAPAS["ml"] = cmd_ml
    print(f"\nResultados de la robustez en {alt_ml.relative_to(RAIZ)} (tabla_robustez.csv, fila "
          "'Con variables de ETFs (22 predictores)')")


def robustez_diseno(entorno_prueba):
    """Pruebas de robustez del diseño. Los escenarios del target y el trimestral se guardan en resultados_ml junto
    a los principales; el universo sin Sector Equity, en sus propias carpetas. La evaluación final las reúne todas
    en tabla_robustez.csv, tabla_precision_escenarios.csv y tablas_machine_learning.xlsx."""
    principal = RESULTADOS / "resultados_ml"
    if not (principal / "predicciones_oos_base.csv.gz").exists():
        sys.exit("Antes hay que ejecutar la etapa ml normal (python ejecutar_todo.py ml).")
    cmd_ml = ETAPAS["ml"]
    ejecutar("variables")   # crea también el panel trimestral (datos_ml/dataset_ml_trimestral.csv.gz)
    for esc in ["trimestral", "target_sin_media", "target_winsor"]:
        ETAPAS["ml"] = ["machine_learning.py", "entrenar", esc]
        ejecutar("ml", entorno_prueba)
    entorno = {"EXCLUIR_SECTORIALES": "1", "CARPETA_DATOS_ML": "datos_ml_sin_sectoriales",
               "CARPETA_SALIDA": "resultados_ml_sin_sectoriales", **entorno_prueba}
    ejecutar("variables", entorno)
    ETAPAS["ml"] = ["machine_learning.py", "entrenar", "base"]
    ejecutar("ml", entorno)
    ETAPAS["ml"] = ["machine_learning.py", "evaluar"]
    ejecutar("ml", entorno)
    ejecutar("ml", entorno_prueba)   # evaluación principal, con todas las pruebas
    ETAPAS["ml"] = cmd_ml
    print("\nResultados en resultados/resultados_ml: tabla_robustez.csv, tabla_precision_escenarios.csv, "
          "tabla_contraste_paper.csv, tabla_ordenaciones_simples.csv y tablas_machine_learning.xlsx")


ESCENARIOS_TUTORIA = ["alpha_tstats_betas", "alpha_betas", "rf_1000", "gb_prof2", "gb_interacciones"]
ESCENARIOS_TUTORIA2 = ["pocas_variables", "alpha_bruto"]


def pruebas_tutoria(entorno_prueba, evaluar=True, seguir_si_falla=False, escenarios=None):
    """Pruebas de la tutoría del 6-11-2026 (o las de `escenarios`). Se guardan en resultados_ml junto a los
    escenarios principales. Con seguir_si_falla (ejecución completa de noche), si una prueba falla se avisa y se
    sigue con las demás."""
    if not (RESULTADOS / "resultados_ml" / "predicciones_oos_base.csv.gz").exists():
        sys.exit("Antes hay que ejecutar la etapa ml normal (python ejecutar_todo.py ml).")
    cmd_ml = ETAPAS["ml"]
    for esc in (escenarios or ESCENARIOS_TUTORIA):
        ETAPAS["ml"] = ["machine_learning.py", "entrenar", esc]
        try:
            ejecutar("ml", entorno_prueba)
        except SystemExit as e:
            if not seguir_si_falla:
                raise
            print(f"*** AVISO: la prueba {esc} ha fallado ({e}); se sigue con las demás ***", flush=True)
    if evaluar:
        ETAPAS["ml"] = ["machine_learning.py", "evaluar"]
        ejecutar("ml", entorno_prueba)
    ETAPAS["ml"] = cmd_ml
    print("\nResultados en resultados/resultados_ml: tabla_pruebas_tutoria_formato.csv y la hoja 'Pruebas tutoría' "
          "de tablas_machine_learning.xlsx")


def todo_completo(entorno_prueba):
    """Todo desde cero con los mismos datos. La última etapa (la evaluación de robustez_diseno) reúne todos los
    escenarios y las carpetas de robustez en las tablas finales."""
    ejecutar("limpieza")
    ejecutar("variables")
    ejecutar("ml", entorno_prueba)            # escenarios principales, SHAP y evaluación
    pruebas_tutoria(entorno_prueba, evaluar=False, seguir_si_falla=True)
    pruebas_tutoria(entorno_prueba, evaluar=False, seguir_si_falla=True, escenarios=ESCENARIOS_TUTORIA2)
    robustez_sin_winsorizar(entorno_prueba)
    robustez_diseno(entorno_prueba)           # termina con la evaluación principal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etapas", nargs="*", help="limpieza, variables y/o ml (por defecto, las tres)")
    ap.add_argument("--prueba", type=int, metavar="N", help="machine learning solo con N meses fuera de muestra")
    ap.add_argument("--robustez-sin-winsorizar", action="store_true",
                    help="repetir el escenario con variables de ETFs sin winsorizar el bloque ETF")
    ap.add_argument("--robustez-diseno", action="store_true",
                    help="pruebas de robustez del diseño: trimestral, target sin media, target winsorizado, "
                         "sin Sector Equity, ordenaciones simples, costes y contrastes")
    ap.add_argument("--pruebas-tutoria", action="store_true",
                    help="pruebas de la tutoría del 6-11-2026 (alpha y betas sin t-stat, 1.000 árboles, "
                         "profundidad 2 e interacciones rendimiento x actividad)")
    ap.add_argument("--pruebas-tutoria-2", action="store_true",
                    help="pruebas de la tutoría del 13-11-2026 (modelo con 5 variables y alpha bruto) y evaluación, "
                         "que añade el método 2 diario, la persistencia y el aprendizaje por año")
    ap.add_argument("--todo-completo", action="store_true",
                    help="todo desde cero: etapas, pruebas de la tutoría y todas las pruebas de robustez")
    a = ap.parse_args()
    malas = [e for e in a.etapas if e not in ETAPAS]
    if malas:
        ap.error(f"etapa desconocida: {', '.join(malas)} (válidas: {', '.join(ETAPAS)})")
    comprobar_entorno()
    entorno_prueba = {"PRUEBA_MESES": str(a.prueba)} if a.prueba else {}
    t0 = time.time()
    if a.todo_completo:
        todo_completo(entorno_prueba)
    elif a.pruebas_tutoria:
        pruebas_tutoria(entorno_prueba)
    elif a.pruebas_tutoria_2:
        pruebas_tutoria(entorno_prueba, escenarios=ESCENARIOS_TUTORIA2)
    elif a.robustez_sin_winsorizar:
        robustez_sin_winsorizar(entorno_prueba)
    elif a.robustez_diseno:
        robustez_diseno(entorno_prueba)
    else:
        for etapa in (a.etapas or list(ETAPAS)):
            ejecutar(etapa, entorno_prueba if etapa == "ml" else None)
    print(f"\nTodo terminado en {(time.time() - t0) / 60:.1f} min. Resultados en {RESULTADOS.relative_to(RAIZ)}/")


if __name__ == "__main__":
    main()
