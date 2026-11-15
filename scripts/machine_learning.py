"""
Script 3 – Machine learning: réplica de DeMiguel, Gil-Bazo, Nogales y Santos (2023, JFE 150, 103737)
"Machine learning and fund characteristics help to select mutual funds with positive alpha",
adaptada a ETFs activos de renta variable estadounidense y a frecuencia mensual.

Modelos como en el paper: OLS, elastic net, gradient boosting con xgboost (caret 'xgbTree') y random forest.
Se basa en el código de replicación del paper (code_for_ML_methods.Rmd, code_for_EW_method.Rmd,
code_for_AW_method.Rmd, build_table_3/4/5.Rmd, code_for_table_6.Rmd, code_for_Figure_11.Rmd,
StataCodeforFigure10.do y los notebooks de SHAP de las figuras 2-9) y lo traslada a Python.

Uso (normalmente a través de ejecutar_todo.py, en la carpeta del proyecto; las rutas están en rutas.py):
    python scripts/machine_learning.py entrenar base          # modelos + predicciones fuera de muestra (CV temporal)
    python scripts/machine_learning.py entrenar cv_5fold      # robustez: five-fold CV aleatoria, como el paper
    python scripts/machine_learning.py entrenar con_etf       # robustez: 17 variables del paper + 5 de ETFs
    python scripts/machine_learning.py entrenar trimestral    # robustez del diseño: horizonte trimestral
    python scripts/machine_learning.py entrenar target_sin_media   # robustez: target sin la media del mes
    python scripts/machine_learning.py entrenar target_winsor # robustez: target winsorizado (solo entrenamiento)
    Pruebas de la tutoría del 6-11-2026 (ejecutar_todo.py --pruebas-tutoria):
    python scripts/machine_learning.py entrenar alpha_tstats_betas  # alpha sin t-stat + t-stats de las betas
    python scripts/machine_learning.py entrenar alpha_betas   # alpha y betas, ninguna con t-stat
    python scripts/machine_learning.py entrenar rf_1000       # random forest con 1.000 árboles (como el paper)
    python scripts/machine_learning.py entrenar gb_prof2      # gradient boosting con profundidad 2 fija
    python scripts/machine_learning.py entrenar gb_interacciones  # profundidad 2 y solo interacciones
                                                              # rendimiento x actividad
    Pruebas de la tutoría del 13-11-2026 (ejecutar_todo.py --pruebas-tutoria-2):
    python scripts/machine_learning.py entrenar pocas_variables   # 5 predictores: comisión, alpha pasado, value
                                                              # added, R2 y market beta t-stat
    python scripts/machine_learning.py entrenar alpha_bruto   # target = alpha antes de comisiones
    Las otras tres pruebas de esa tutoría no reentrenan y las hace 'evaluar': método 2 con rentabilidades diarias
    (tabla_metodo2_diario), persistencia del alpha (tabla_persistencia*) y aprendizaje por año
    (tabla_aprendizaje_por_anio); además, alpha neto frente a bruto (tabla_alpha_bruto*).
    python scripts/machine_learning.py shap                   # figuras 2-9 (importancia e interacciones SHAP)
    python scripts/machine_learning.py evaluar                # tablas 3-6, figuras 1, 10 y 11, robustez, ordenaciones
                                                              # simples, costes y contrastes (los escenarios que falten
                                                              # se saltan). Todas las carteras se evalúan long-only
                                                              # (10 % superior), 10 % inferior y larga-corta (superior
                                                              # menos inferior) de dos formas: método 1, el alpha
                                                              # mensual fuera de muestra de los ETFs elegidos, promediado
                                                              # (tabla_alpha_mensual); método 2, un solo alpha al final
                                                              # con los cuatro modelos de factores (tablas 3, robustez)
    python scripts/machine_learning.py todo                   # escenarios principales, SHAP y evaluación

Entradas:
    resultados/datos_ml/dataset_ml.csv.gz               target y predictores estandarizados (script 2)
    resultados/datos_ml/caracteristicas_brutas.csv.gz   valores sin estandarizar (TNA para la cartera AW, figura 10)
    resultados/datos_limpios/panel_diario.csv.gz        DRI y DMRI diarios (rentabilidad de las carteras)
    datos_entrada/F-F_Research_Data_5_Factors_2x3_daily.csv, F-F_Momentum_Factor_daily.csv (Ken French)
    datos_entrada/liq_pastor_stambaugh.txt              factor de liquidez de Pástor y Stambaugh (hasta dic-2025)
    Si existen datos_entrada/F-F_Research_Data_5_Factors_2x3.csv y F-F_Momentum_Factor.csv (mensuales) se usan
    directamente; si no, los factores mensuales se obtienen componiendo los diarios.

Salidas en resultados/resultados_ml/.
"""
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.model_selection import KFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Parámetros
# ----------------------------------------------------------------------------------------------
# Rutas del proyecto completo (scripts/rutas.py): resultados/datos_ml/ y resultados/datos_limpios/ ->
# resultados/resultados_ml/ (CARPETA_DATOS_ML y CARPETA_SALIDA cambian las carpetas, p. ej. para la robustez
# sin winsorizar)
import rutas  # noqa: E402

DIR_ML = rutas.DATOS_ML
DIR_LIMPIOS = rutas.DATOS_LIMPIOS
SALIDA = rutas.RESULTADOS_ML

SEMILLA = 1011                 # la del paper (set.seed(1011))
MESES_TRAIN_INICIAL = 24       # 2021-01 a 2022-12: primera predicción con características de 2023-01
RECALIBRAR_CADA = 12           # hiperparámetros por validación cruzada una vez al año (como el paper)
N_FOLDS = 5                    # robustez: five-fold cross-validation (caret trainControl(method = "cv", number = 5))
# Validación principal: TEMPORAL. Se valida con los 12 últimos meses de la ventana de entrenamiento en 4 bloques
# de 3 meses; cada bloque se valida entrenando con TODOS los meses anteriores (mínimo 12). Con 24 meses iniciales:
# entrenar 12 -> validar 3; 15 -> 3; 18 -> 3; 21 -> 3.
CV_BLOQUE_MESES = 3
CV_N_BLOQUES = 4
CV_MIN_TRAIN_MESES = 12
NTREE_RF = int(os.environ.get("NTREE_RF", 500))  # el paper usa 1.000; 500 por tiempo de cómputo (2 núcleos)
NTREE_RF_SHAP = 100            # como en los notebooks de SHAP del paper
NODESIZE_RF = 5                # nodesize por defecto de randomForest en regresión
UMBRALES = [0.80, 0.90, 0.95]  # top 20 %, top 10 % (principal) y top 5 %
UMBRAL_PRINCIPAL = 0.90
NW_LAGS = 12                   # Newey-West con 12 retardos y sin prewhitening, como el paper
N_SHAP_RF = 4000               # observaciones (aleatorias) para los valores SHAP del random forest (coste de cálculo)
N_SHAP_INTERACCIONES = 200     # observaciones (aleatorias) para las interacciones SHAP del random forest
ETA_ROUSSANOV = 0.0048         # deseconomías de escala de Roussanov et al. (2021), figura 10

PRED_PAPER = ["realized alpha lagged", "alpha (intercept t-stat)", "total net assets", "expense ratio",
              "age", "flows", "manager tenure", "turnover ratio", "vol. of flows", "value added",
              "market beta t-stat", "profit. beta t-stat", "invest. beta t-stat", "size beta t-stat",
              "value beta t-stat", "momentum beta t-stat", "R2"]
PRED_ETF = ["spread_medio", "prem_disc_abs_medio", "prem_disc_vol", "semitransparente", "convertido"]
# Pruebas de la tutoría del 6-11-2026. En la literatura se usan las betas, no sus t-stats: (1) el alpha de la regresión
# de 12 meses en lugar de su t-stat, manteniendo los t-stats de las betas; (2) el alpha y las seis betas, ninguna con
# t-stat. Las dos mantienen 17 predictores.
SIN_TSTAT = {"alpha (intercept t-stat)": "alpha (intercept)", "market beta t-stat": "market beta",
             "profit. beta t-stat": "profit. beta", "invest. beta t-stat": "invest. beta",
             "size beta t-stat": "size beta", "value beta t-stat": "value beta", "momentum beta t-stat": "momentum beta"}
PRED_ALPHA_TSTATS = ["alpha (intercept)" if c == "alpha (intercept t-stat)" else c for c in PRED_PAPER]
PRED_ALPHA_BETAS = [SIN_TSTAT.get(c, c) for c in PRED_PAPER]
# Interacciones del paper (figuras 6 y 7): rendimiento pasado x actividad
RENDIMIENTO = ["realized alpha lagged", "alpha (intercept t-stat)", "value added"]
ACTIVIDAD = ["R2", "market beta t-stat"]
# Tutoría del 13-11-2026: modelo con pocas variables (posible sobreajuste con 17). Son las de rendimiento pasado y
# actividad de las figuras 6 y 7 del paper, con la comisión en lugar del t-stat del alpha
PRED_REDUCIDO = ["expense ratio", "realized alpha lagged", "value added", "R2", "market beta t-stat"]
TARGET = "realized alpha"
MODELOS = ["ols", "enet", "gb", "rf"]
NOMBRE = {"ols": "OLS", "enet": "Elastic net", "gb": "Gradient boosting", "rf": "Random forest",
          "ew": "Equally weighted", "aw": "Asset weighted"}
ESCENARIOS = {
    "base": {"predictores": PRED_PAPER, "cv": "temporal"},          # principal (diseño v11)
    "cv_5fold": {"predictores": PRED_PAPER, "cv": "kfold"},         # robustez: como el paper
    "con_etf": {"predictores": PRED_PAPER + PRED_ETF, "cv": "temporal"},
    # Pruebas de robustez del diseño (secciones 13 y 13.1); se ejecutan con ejecutar_todo.py --robustez-diseno
    "trimestral": {"predictores": PRED_PAPER, "cv": "temporal", "datos": "dataset_ml_trimestral.csv.gz",
                   "horizonte": 3},                                 # predice el trimestre siguiente; cartera 3 meses
    "target_sin_media": {"predictores": PRED_PAPER, "cv": "temporal", "target": "sin_media"},
    "target_winsor": {"predictores": PRED_PAPER, "cv": "temporal", "target": "winsor"},
    # Pruebas de la tutoría del 6-11-2026; se ejecutan con ejecutar_todo.py --pruebas-tutoria. "modelos" limita los
    # modelos que se entrenan (los demás no cambian respecto al escenario principal).
    "alpha_tstats_betas": {"predictores": PRED_ALPHA_TSTATS, "cv": "temporal"},
    "alpha_betas": {"predictores": PRED_ALPHA_BETAS, "cv": "temporal"},
    "rf_1000": {"predictores": PRED_PAPER, "cv": "temporal", "modelos": ["rf"], "ntree": 1000},
    "gb_prof2": {"predictores": PRED_PAPER, "cv": "temporal", "modelos": ["gb"], "gb_profundidad": 2},
    "gb_interacciones": {"predictores": PRED_PAPER, "cv": "temporal", "modelos": ["gb"], "gb_profundidad": 2,
                         "gb_interacciones": (RENDIMIENTO, ACTIVIDAD)},
    # Pruebas de la tutoría del 13-11-2026; se ejecutan con ejecutar_todo.py --pruebas-tutoria-2.
    # pocas_variables: los cuatro modelos con 5 predictores. alpha_bruto: el target es el alpha antes de comisiones
    # (alpha neto + comisión anual / 12), para separar la habilidad del efecto mecánico de la comisión
    "pocas_variables": {"predictores": PRED_REDUCIDO, "cv": "temporal"},
    "alpha_bruto": {"predictores": PRED_PAPER, "cv": "temporal", "bruto": True},
}
ESCENARIOS_PRINCIPALES = ["base", "cv_5fold", "con_etf"]            # los que ejecuta 'todo'
ESCENARIOS_TUTORIA = ["alpha_tstats_betas", "alpha_betas", "rf_1000", "gb_prof2", "gb_interacciones"]
ESCENARIOS_TUTORIA2 = ["pocas_variables", "alpha_bruto"]
NW_LAGS_DIARIO = 21            # método 2 con rentabilidades diarias: Newey-West con un mes de días hábiles
DIAS_MES = 21                  # el alpha diario se multiplica por 21 para expresarlo en % mensual
PERSISTENCIA_MESES = [1, 3, 6, 12]   # alpha medio de los últimos k meses para las carteras de persistencia
INICIO_TENENCIA = pd.Period("2023-01", "M")   # trimestral: primera cartera en el 1T de 2023 (formada en dic-2022)
CV_MIN_TRAIN_TRIM = 3          # trimestral: mínimo de trimestres de entrenamiento en cada bloque de validación
NW_LAGS_TRIM = 4               # trimestral: Newey-West con 4 retardos (un año) en la precisión de las predicciones
# Alpha FF5+MOM del paper (tablas 3 y 4), para el contraste frente a sus resultados
ALPHA_PAPER = {"gb_top10": 0.197, "rf_top10": 0.224, "enet_top10": 0.091, "ols_top10": 0.101,
               "gb_top10-ols_top10": 0.096, "rf_top10-ols_top10": 0.123}

_T0 = time.time()


def log(msg):
    linea = f"[{(time.time() - _T0) / 60:6.1f} min] {msg}"
    print(linea, flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    with open(SALIDA / "log_machine_learning.txt", "a", encoding="utf-8") as f:
        f.write(linea + "\n")


# ----------------------------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------------------------
def cargar_dataset(fichero="dataset_ml.csv.gz"):
    d = pd.read_csv(DIR_ML / fichero)
    d["mes"] = pd.PeriodIndex(d["mes_caracteristicas"], freq="M")
    return d.sort_values(["mes", "fundno"]).reset_index(drop=True)


def cargar_brutas():
    b = pd.read_csv(DIR_ML / "caracteristicas_brutas.csv.gz")
    b["mes"] = pd.PeriodIndex(b["mes"], freq="M")
    return b.rename(columns={"isin": "fundno"})


def _leer_ff(path, cols):
    filas = []
    with open(path, encoding="latin-1") as f:
        for linea in f:
            p = [x.strip() for x in linea.strip().split(",")]
            if len(p) == len(cols) + 1 and p[0].isdigit() and len(p[0]) in (6, 8):
                filas.append(p)
    df = pd.DataFrame([[float(x) for x in p[1:]] for p in filas], index=[p[0] for p in filas], columns=cols)
    return df.mask(df <= -99.99) / 100.0


def factores_mensuales():
    """Factores mensuales en %. Si no hay ficheros mensuales de Ken French, se componen los diarios."""
    f5m, momm = rutas.FF5_MENSUAL, rutas.MOM_MENSUAL
    if f5m.exists() and momm.exists():
        f5 = _leer_ff(f5m, ["MKT", "SMB", "HML", "RMW", "CMA", "RF"])
        f5 = f5[f5.index.str.len() == 6]
        mom = _leer_ff(momm, ["MOM"])
        mom = mom[mom.index.str.len() == 6]
        f = f5.join(mom, how="inner")
        f.index = pd.PeriodIndex(f.index, freq="M")
        fuente = "ficheros mensuales de Ken French"
    else:
        d5 = _leer_ff(rutas.FF5_DIARIO, ["MKT", "SMB", "HML", "RMW", "CMA", "RF"])
        dm = _leer_ff(rutas.MOM_DIARIO, ["MOM"])
        d = d5.join(dm, how="inner")
        d.index = pd.to_datetime(d.index, format="%Y%m%d")
        g = d.groupby(d.index.to_period("M"))
        comp = lambda s: (1 + s).prod() - 1  # noqa: E731
        f = pd.DataFrame({
            "RF": g["RF"].apply(comp),
            "MKT": g.apply(lambda x: (1 + x["MKT"] + x["RF"]).prod() - 1) - g["RF"].apply(comp),
            **{c: g[c].apply(comp) for c in ["SMB", "HML", "RMW", "CMA", "MOM"]},
        })
        fuente = "factores diarios de Ken French compuestos a mes"
    liq = pd.read_csv(rutas.LIQUIDEZ, sep=r"\s+", comment="%", header=None,
                      names=["mes", "nivel", "innov", "negociado"], dtype={"mes": str})
    liq.index = pd.PeriodIndex(liq["mes"], freq="M")
    f["LIQ"] = liq["innov"]  # columna 3 del fichero, como LIQ[,c(1,3)] en el código del paper
    return f * 100, fuente


def factores_diarios():
    """Factores diarios en % (FF5 y momentum de Ken French) y los mismos factores con un día de retraso (_1), para
    la versión de Dimson. No hay LIQ diario: el de Pástor y Stambaugh es mensual."""
    d5 = _leer_ff(rutas.FF5_DIARIO, ["MKT", "SMB", "HML", "RMW", "CMA", "RF"])
    dm = _leer_ff(rutas.MOM_DIARIO, ["MOM"])
    d = d5.join(dm, how="inner") * 100
    d.index = pd.to_datetime(d.index, format="%Y%m%d")
    d = d.sort_index()
    for c in ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"]:
        d[f"{c}_1"] = d[c].shift(1)
    return d


def comisiones_mensuales(brutas):
    """Comisión total anual (%) de cada ETF en cada mes, para pasar del alpha neto al bruto (alpha + comisión / 12):
    la de la última memoria anual publicada (la variable expense ratio); si falta, la del folleto actual (si está
    entre 0 y 5 %); si tampoco hay, la mediana de los ETFs de ese mes."""
    est = pd.read_csv(DIR_LIMPIOS / "etf_estaticos.csv", usecols=["isin", "er_folleto_actual"])
    folleto = est.set_index("isin")["er_folleto_actual"]
    folleto = folleto.where((folleto > 0) & (folleto <= 5))
    c = brutas[["mes", "fundno", "expense_ratio"]].copy()
    c["er"] = c["expense_ratio"].fillna(c["fundno"].map(folleto))
    c["er"] = c["er"].fillna(c.groupby("mes")["er"].transform("median"))
    return c.set_index(["mes", "fundno"])["er"]


def precios_diarios(columna="dri"):
    p = pd.read_csv(DIR_LIMPIOS / "panel_diario.csv.gz", usecols=["isin", "fecha", columna])
    p = p.pivot(index="fecha", columns="isin", values=columna)
    p.index = pd.to_datetime(p.index)
    p = p.sort_index()
    ultimo = p.apply(lambda s: s.last_valid_index())
    p = p.ffill().where(p.index.values[:, None] <= ultimo.reindex(p.columns).values[None, :])
    return p, ultimo


# ----------------------------------------------------------------------------------------------
# Modelos (equivalentes a caret::train con las rejillas por defecto, tuneLength = 3). Como en el código del
# paper: OLS = method "lm", elastic net = "glmnet", gradient boosting = "xgbTree" (paquete xgboost) y
# random forest = "rf".
# ----------------------------------------------------------------------------------------------
def rejilla_enet(X, y):
    """caret 'glmnet': alpha = seq(0.1, 1, length = 3); lambda = 3 valores intermedios de una
    senda de glmnet con nlambda = 5 y alpha = 0.5 (se quitan el primero y el último)."""
    Xs = (X - X.mean(0)) / X.std(0)
    lmax = np.max(np.abs(Xs.T @ (y - y.mean()))) / (len(y) * 0.5)
    senda = lmax * np.logspace(0, -4, 5)  # lambda.min.ratio = 1e-4 cuando n > p
    return [{"alpha": a, "lambda": l} for a in [0.1, 0.55, 1.0] for l in senda[1:4]]


# caret 'xgbTree' con tuneLength = 3: max_depth 1:3, eta {0,3; 0,4}, gamma 0, colsample_bytree {0,6; 0,8},
# min_child_weight 1, subsample {0,5; 0,75; 1} y nrounds {50, 100, 150}
REJILLA_GB = [{"max_depth": md, "eta": eta, "colsample": cs, "subsample": ss}
              for md, eta, cs, ss in product([1, 2, 3], [0.3, 0.4], [0.6, 0.8], [0.5, 0.75, 1.0])]
NROUNDS = [50, 100, 150]
# Parámetros de xgboost que la rejilla de caret deja fijos, con los valores por defecto del xgboost de R (1.x)
# que usaba el código del paper: gamma 0, min_child_weight 1, lambda 1, alpha 0, base_score 0,5 y el método de
# construcción de árboles exacto (el que elegía tree_method = "auto" con muestras de este tamaño).
XGB_FIJOS = {"objective": "reg:squarederror", "gamma": 0.0, "min_child_weight": 1.0, "reg_lambda": 1.0,
             "reg_alpha": 0.0, "base_score": 0.5, "tree_method": "exact"}


def rejilla_rf(p):
    """caret var_seq(p, len = 3): floor(seq(2, p, length = 3))."""
    return sorted(set(int(v) for v in np.floor(np.linspace(2, p, 3))))


class EnetEstandarizado:
    """glmnet estandariza internamente los predictores; aquí igual (desviación con 1/n)."""

    def __init__(self, alpha, lam):
        self.alpha, self.lam = alpha, lam

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        self.m = ElasticNet(alpha=self.lam, l1_ratio=self.alpha, max_iter=20000, tol=1e-6)
        self.m.fit((X - self.mu) / self.sd, y)
        return self

    def predict(self, X):
        return self.m.predict((X - self.mu) / self.sd)

    @property
    def coef_original(self):
        return self.m.coef_ / self.sd


def _gb(h, nrounds, n_jobs=1, restricciones=None):
    """Gradient boosting con xgboost, como caret 'xgbTree' en el código del paper. colsample_bytree sortea las
    variables una vez por árbol (no en cada división, como hacía GradientBoostingRegressor de sklearn).
    `restricciones`: interaction_constraints de xgboost (listas de índices de variables que pueden combinarse en
    una misma rama), para la prueba de interacciones rendimiento x actividad."""
    try:
        from xgboost import XGBRegressor
    except ImportError as e:
        raise ImportError("Falta el paquete xgboost: pip install xgboost") from e
    return XGBRegressor(n_estimators=int(nrounds), max_depth=int(h["max_depth"]), learning_rate=float(h["eta"]),
                        subsample=float(h["subsample"]), colsample_bytree=float(h["colsample"]),
                        random_state=SEMILLA, n_jobs=n_jobs, **XGB_FIJOS,
                        # como texto ("[[0, 9], ...]"): así xgboost lo lee como índices de columna. Si se le pasa
                        # una lista, las versiones recientes la interpretan como NOMBRES de variables y fallan
                        **({"interaction_constraints": str(restricciones)} if restricciones else {}))


def _rf(mtry, ntree=None):
    return RandomForestRegressor(n_estimators=ntree or NTREE_RF, max_features=int(mtry), min_samples_leaf=NODESIZE_RF,
                                 bootstrap=True, random_state=SEMILLA, n_jobs=2)


def ajustar(modelo, h, X, y, opc=None):
    """`opc`: opciones de las pruebas (ntree del random forest, restricciones de interacción del gradient boosting)."""
    opc = opc or {}
    if modelo == "ols":
        return LinearRegression().fit(X, y)
    if modelo == "enet":
        return EnetEstandarizado(h["alpha"], h["lambda"]).fit(X, y)
    if modelo == "gb":
        return _gb(h, h["nrounds"], n_jobs=2, restricciones=opc.get("restricciones")).fit(X, y)
    if modelo == "rf":
        return _rf(h["mtry"], opc.get("ntree")).fit(X, y)
    raise ValueError(modelo)


def folds(meses_fila, tipo, horizonte=1):
    """kfold: 5 particiones aleatorias de filas (caret, robustez). temporal (principal): los 12 últimos meses de
    la ventana se dividen en 4 bloques de 3 meses; cada bloque se valida entrenando con todos los meses anteriores
    (expanding, mínimo CV_MIN_TRAIN_MESES). Los meses nunca se parten entre entrenamiento y validación.
    Con horizonte trimestral cada periodo es un trimestre: 4 bloques de 1 trimestre (los 4 últimos) y un mínimo
    de CV_MIN_TRAIN_TRIM trimestres de entrenamiento."""
    n = len(meses_fila)
    if tipo == "kfold":
        return list(KFold(N_FOLDS, shuffle=True, random_state=SEMILLA).split(np.arange(n)))
    meses = np.array(sorted(set(meses_fila)))
    bloque = max(CV_BLOQUE_MESES // horizonte, 1)
    min_train = CV_MIN_TRAIN_MESES if horizonte == 1 else CV_MIN_TRAIN_TRIM
    n_val = bloque * CV_N_BLOQUES
    assert len(meses) >= min_train + n_val, "Ventana demasiado corta para la CV temporal"
    inicio_val = len(meses) - n_val
    out = []
    for k in range(CV_N_BLOQUES):
        a = inicio_val + k * bloque
        tr = np.isin(meses_fila, meses[:a])
        va = np.isin(meses_fila, meses[a:a + bloque])
        out.append((np.where(tr)[0], np.where(va)[0]))
    return out


def transformar_target(y, meses_fila, tipo):
    """Robustez del diseño (13.1), SOLO en el entrenamiento: 'sin_media' resta la media cross-sectional del mes
    (quita el shock común; la selección solo depende del orden); 'winsor' winsoriza P1-P99 dentro de cada mes."""
    if tipo is None:
        return y
    s = pd.Series(y)
    g = s.groupby(np.asarray(meses_fila))
    if tipo == "sin_media":
        return (s - g.transform("mean")).to_numpy()
    if tipo == "winsor":
        return s.clip(g.transform(lambda x: x.quantile(0.01)), g.transform(lambda x: x.quantile(0.99))).to_numpy()
    raise ValueError(tipo)


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _cv_gb(h, X, y, tr, va, restricciones=None):
    """Un solo ajuste con el máximo de árboles; el error con 50 y 100 árboles sale de sus primeros árboles
    (como hace caret con xgbTree)."""
    m = _gb(h, max(NROUNDS), restricciones=restricciones).fit(X[tr], y[tr])
    return {nr: _rmse(y[va], m.predict(X[va], iteration_range=(0, nr))) for nr in NROUNDS}


def calibrar(modelo, X, y, meses_fila, tipo_cv, horizonte=1, opc=None):
    """Devuelve (hiperparámetros elegidos, tabla de RMSE de validación). `opc`: opciones de las pruebas
    (gb_profundidad fija la profundidad del gradient boosting; ntree y restricciones como en ajustar)."""
    opc = opc or {}
    if modelo == "ols":
        return {}, None
    particiones = folds(meses_fila, tipo_cv, horizonte)
    if modelo == "enet":
        rej = rejilla_enet(X, y)
        rmse = [np.mean([_rmse(y[va], EnetEstandarizado(h["alpha"], h["lambda"]).fit(X[tr], y[tr]).predict(X[va]))
                         for tr, va in particiones]) for h in rej]
        tabla = pd.DataFrame(rej).assign(rmse=rmse)
    elif modelo == "gb":
        rejilla = REJILLA_GB
        if opc.get("gb_profundidad"):   # profundidad fija: el resto de la rejilla se sigue eligiendo por validación
            rejilla = [{**h, "max_depth": opc["gb_profundidad"]} for h in REJILLA_GB if h["max_depth"] == 1]
        trabajos = [(i, k) for i in range(len(rejilla)) for k in range(len(particiones))]
        res = Parallel(n_jobs=2)(delayed(_cv_gb)(rejilla[i], X, y, *particiones[k], opc.get("restricciones"))
                                 for i, k in trabajos)
        filas = []
        for i, h in enumerate(rejilla):
            r = [res[j] for j, (ii, _) in enumerate(trabajos) if ii == i]
            for nr in NROUNDS:
                filas.append({**h, "nrounds": nr, "rmse": np.mean([x[nr] for x in r])})
        tabla = pd.DataFrame(filas)
    elif modelo == "rf":
        filas = []
        for mtry in rejilla_rf(X.shape[1]):
            filas.append({"mtry": mtry, "rmse": np.mean([_rmse(y[va], _rf(mtry, opc.get("ntree")).fit(X[tr], y[tr]).predict(X[va]))
                                                         for tr, va in particiones])})
        tabla = pd.DataFrame(filas)
    mejor = tabla.loc[tabla["rmse"].idxmin()].drop("rmse").to_dict()
    for k in ("max_depth", "nrounds", "mtry"):
        if k in mejor:
            mejor[k] = int(mejor[k])
    return mejor, tabla


def comprobar_interacciones(modelo, restricciones):
    """Recorre las ramas de los árboles de xgboost y comprueba que cada una solo combina variables de un mismo grupo
    permitido. Devuelve (ramas que lo incumplen, ramas con una interacción, ramas en total)."""
    grupos = [set(g) for g in restricciones]
    df = modelo.get_booster().trees_to_dataframe().set_index("ID")
    malas = con_inter = total = 0
    for arbol in df["Tree"].unique():
        pila = [(f"{arbol}-0", frozenset())]
        while pila:
            nid, usadas = pila.pop()
            n = df.loc[nid]
            if n["Feature"] == "Leaf":
                total += 1
                malas += not any(usadas <= g for g in grupos)
                con_inter += len(usadas) > 1
                continue
            f = int(str(n["Feature"]).lstrip("f"))
            pila += [(n["Yes"], usadas | {f}), (n["No"], usadas | {f})]
    return malas, con_inter, total


# ----------------------------------------------------------------------------------------------
# Paso 1: ventana expansiva, calibración y predicción fuera de muestra
# ----------------------------------------------------------------------------------------------
def meses_oos(d, horizonte=1):
    meses = sorted(d["mes"].unique())
    p, _ = precios_diarios()
    ultimo_mes_ret = p.index.max().to_period("M")
    if horizonte > 1:   # trimestral: cierres de trimestre desde dic-2022 (primera cartera, 1T de 2023)
        return [m for m in meses if m + 1 >= INICIO_TENENCIA and m + 1 <= ultimo_mes_ret]
    return [m for m in meses[MESES_TRAIN_INICIAL:] if m + 1 <= ultimo_mes_ret]


def entrenar(escenario):
    cfg = ESCENARIOS[escenario]
    pred_cols, tipo_cv = cfg["predictores"], cfg["cv"]
    h = cfg.get("horizonte", 1)
    d = cargar_dataset(cfg.get("datos", "dataset_ml.csv.gz"))
    if cfg.get("bruto"):
        # Alpha bruto de t+1 = alpha neto + comisión anual / 12, con la comisión conocida al cierre de t (la del
        # predictor expense ratio, con los respaldos de comisiones_mensuales). Las predicciones guardan este target
        com = comisiones_mensuales(cargar_brutas())
        d[TARGET] = d[TARGET] + com.reindex(list(zip(d["mes"], d["fundno"]))).to_numpy() / 1200
    oos = meses_oos(d, h)
    if os.environ.get("PRUEBA_MESES"):  # ejecución de prueba
        oos = oos[:int(os.environ["PRUEBA_MESES"])]
    periodo = "trimestres" if h > 1 else "meses"
    modelos = cfg.get("modelos", MODELOS)
    opc = {"ntree": cfg.get("ntree"), "gb_profundidad": cfg.get("gb_profundidad")}
    if cfg.get("gb_interacciones"):
        # Solo se permiten ramas con una variable de rendimiento y una de actividad (cada pareja es un grupo); las
        # demás variables forman grupos de una sola variable: entran en el modelo, pero sin interactuar.
        perf, act = cfg["gb_interacciones"]
        ip, ia = [pred_cols.index(c) for c in perf], [pred_cols.index(c) for c in act]
        opc["restricciones"] = [[i, j] for i in ip for j in ia] + [[i] for i in range(len(pred_cols))
                                                                 if i not in ip + ia]
    log(f"Escenario {escenario}: {len(pred_cols)} predictores, CV {tipo_cv}, target "
        f"{'alpha bruto (antes de comisiones)' if cfg.get('bruto') else cfg.get('target') or 'sin transformar'}; "
        f"modelos {', '.join(modelos)}"
        + "".join(f"; {k} = {v}" for k, v in opc.items() if v and k != "restricciones")
        + ("; interacciones solo rendimiento x actividad" if "restricciones" in opc else "")
        + f"; {len(oos)} {periodo} fuera de muestra ({oos[0]} a {oos[-1]})")
    hiper, cv_tablas, preds = {}, [], []
    for k, t in enumerate(oos):
        # Se entrena con los pares cuyo target ya se conoce al cierre de t: características hasta t - horizonte
        train = d[(d["mes"] <= t - h) & d[TARGET].notna()]
        test = d[d["mes"] == t]
        X = train[pred_cols].to_numpy(float)
        y = transformar_target(train[TARGET].to_numpy(float), train["mes"].astype(str).to_numpy(), cfg.get("target"))
        Xt = test[pred_cols].to_numpy(float)
        recalibra = k % max(RECALIBRAR_CADA // h, 1) == 0
        if recalibra:
            for mod in modelos:
                t1 = time.time()
                hiper[mod], tabla = calibrar(mod, X, y, train["mes"].astype(str).to_numpy(), tipo_cv, h, opc)
                if tabla is not None:
                    cv_tablas.append(tabla.assign(modelo=mod, mes_calibracion=str(t)))
                log(f"  {t} calibración {mod}: {hiper[mod]} ({time.time() - t1:.0f} s)")
        fila = test[["mes", "fundno", TARGET]].copy()
        for mod in modelos:
            m_aj = ajustar(mod, hiper[mod], X, y, opc)
            fila[mod] = m_aj.predict(Xt)
            if recalibra and mod == "gb" and "restricciones" in opc:
                try:
                    malas, con_inter, total = comprobar_interacciones(m_aj, opc["restricciones"])
                    log(f"  {t} comprobación de las interacciones: {total:,} ramas, {con_inter:,} con interacción "
                        f"rendimiento x actividad, {malas} que incumplen las restricciones")
                except Exception as e:   # noqa: BLE001 (la comprobación no debe parar el entrenamiento)
                    log(f"  {t} no se pudo comprobar las interacciones: {e}")
        fila["n_train"] = len(train)
        preds.append(fila)
        log(f"  {t}: entrenamiento con {len(train):,} obs. ({train['mes'].min()}-{train['mes'].max()}), "
            f"predicción para {len(test)} ETFs")
        pd.concat(preds).assign(mes=lambda x: x["mes"].astype(str)).to_csv(
            SALIDA / f"predicciones_oos_{escenario}.csv.gz", index=False)
    if cv_tablas:
        pd.concat(cv_tablas).to_csv(SALIDA / f"validacion_cruzada_{escenario}.csv", index=False)
    log(f"Escenario {escenario} terminado")


def leer_predicciones(escenario):
    f = SALIDA / f"predicciones_oos_{escenario}.csv.gz"
    if not f.exists():
        return None
    p = pd.read_csv(f)
    p["mes"] = pd.PeriodIndex(p["mes"], freq="M")
    return p


# ----------------------------------------------------------------------------------------------
# Paso 2: carteras (buy-and-hold durante el mes t+1; si un ETF desaparece, su valor se reparte
# entre los demás, como computePortfolioReturns del paper pero con datos diarios)
# ----------------------------------------------------------------------------------------------
class Carteras:
    def __init__(self, columna="dri"):
        self.p, self.ultimo = precios_diarios(columna)
        self.dias = self.p.index
        self.mes_dia = self.dias.to_period("M")

    def rentabilidad(self, isins, pesos, mes, diaria=False):
        """Rentabilidad de la cartera en el mes `mes` y pesos finales (para el turnover).
        Cada posición evoluciona con su rentabilidad diaria (buy-and-hold). Si un ETF deja de
        cotizar, su valor se reparte entre los demás en proporción a su peso; si no queda
        ninguno, se mantiene en liquidez con rentabilidad 0. Con diaria=True devuelve la serie de
        rentabilidades diarias de esa misma cartera dentro del mes (método 2 con datos diarios)."""
        vacia = pd.Series(dtype=float) if diaria else np.nan
        isins = np.asarray(list(isins))
        w = np.asarray(pesos, float)
        sel = np.where(self.mes_dia == mes)[0]
        if len(sel) == 0 or len(isins) == 0:
            return vacia, {}
        esta = self.p.columns.get_indexer(isins) >= 0
        isins, w = isins[esta], w[esta]
        if len(isins) == 0 or w.sum() <= 0:   # ningún ETF con precios: no hay cartera ese mes
            return vacia, {}
        i0, i1 = sel[0] - 1, sel[-1] + 1
        P = self.p.iloc[i0:i1, self.p.columns.get_indexer(isins)].to_numpy(float)
        fechas = self.dias[i0:i1]
        ult = pd.DatetimeIndex(self.ultimo.reindex(isins).to_numpy())
        V = w / w.sum()
        liquidez = 0.0
        vivo = ~np.isnan(P[0])
        valores = []
        for j in range(len(fechas)):
            if j > 0:
                r = P[j] / P[j - 1] - 1
                ok = vivo & ~np.isnan(r)
                V = np.where(ok, V * (1 + np.nan_to_num(r)), V)
            muere = (vivo & (ult <= fechas[j]) & (j < len(fechas) - 1)) | (~vivo & (V > 0))
            if j + 1 < len(fechas):
                muere |= vivo & np.isnan(P[j + 1])
            if muere.any():
                caja = V[muere].sum()
                V[muere] = 0
                vivo = vivo & ~muere
                if vivo.any() and V[vivo].sum() > 0:
                    V[vivo] += caja * V[vivo] / V[vivo].sum()
                else:
                    liquidez += caja
            valores.append(V.sum() + liquidez)
        tot = V.sum() + liquidez
        pesos_fin = {i: v / tot for i, v in zip(isins, V) if v > 0}
        if diaria:   # el primer valor es el cierre del mes anterior (1): el producto de (1 + r) es la mensual
            v = np.asarray(valores)
            return pd.Series(v[1:] / v[:-1] - 1, index=fechas[1:]), pesos_fin
        return float(tot - 1), pesos_fin


def pesos_top(pred, umbral):
    """Igual que weights.in.top.funds + w.ew del paper: ETFs con predicción > cuantil(umbral), mismo peso."""
    sel = pred > np.quantile(pred, umbral)
    return sel


ORDENACIONES_SIMPLES = [("realized alpha lagged", "mayor"), ("alpha (intercept t-stat)", "mayor"),
                         ("value added", "mayor"), ("expense ratio", "menor")]


def spreads_fin_de_mes():
    """Spread (% del precio) de cada ETF al cierre de cada mes: último dato diario del mes; si falta, la mediana
    de los ETFs de ese mes. Para el coste de negociación (medio spread sobre el importe negociado)."""
    s = pd.read_csv(DIR_LIMPIOS / "panel_diario.csv.gz", usecols=["isin", "fecha", "spread"])
    s = s.pivot(index="fecha", columns="isin", values="spread")
    s.index = pd.to_datetime(s.index)
    s = s.sort_index().groupby(s.sort_index().index.to_period("M")).last()
    return s.T.fillna(s.median(axis=1)).T


def series_carteras(preds, brutas, carteras, sufijo="", spreads=None, comisiones=None, com_out=None):
    """Rentabilidades mensuales de todas las carteras a partir de las predicciones fuera de muestra.
    Con `spreads`, a cada cartera se le resta en cada rebalanceo medio spread sobre el importe negociado
    (diseño 13.1; la primera compra cuenta como rotación completa).
    Con `comisiones` (comisiones_mensuales) y un diccionario `com_out`, guarda en com_out[mes][cartera] la comisión
    mensual media de la cartera al formarla (en decimal), para pasar de su rentabilidad neta a la bruta. Es una
    aproximación: usa los pesos iniciales y no la deriva de los pesos dentro del mes."""
    filas, turnover, composicion = [], {}, []
    pesos_prev = {}
    tna = brutas.set_index(["mes", "fundno"])["tna"]
    mods = [m for m in MODELOS if m in preds.columns]   # las pruebas de un solo modelo solo traen esa columna
    for t, g in preds.groupby("mes"):
        h = t + 1
        fila = {"mes": str(h)}
        if com_out is not None:
            com_t = comisiones.xs(t, level=0) if t in comisiones.index.get_level_values(0) else pd.Series(dtype=float)
            com_mes = com_out.setdefault(str(h), {})
        defs = {}
        for mod in mods:
            v = g[mod].to_numpy()
            for u in UMBRALES:
                corte = int(round((1 - u) * 100))
                s = pesos_top(v, u)
                defs[f"{mod}_top{corte}"] = (g["fundno"][s], np.ones(s.sum()))
                s = v < np.quantile(v, 1 - u)     # pata corta de la larga-corta: el corte% con peor predicción
                defs[f"{mod}_bottom{corte}"] = (g["fundno"][s], np.ones(s.sum()))
            q = pd.qcut(pd.Series(v).rank(method="first"), 5, labels=False).to_numpy()
            for k in range(5):
                defs[f"{mod}_q{k + 1}"] = (g["fundno"][q == k], np.ones((q == k).sum()))
        defs["ew"] = (g["fundno"], np.ones(len(g)))
        w_aw = tna.reindex(list(zip([t] * len(g), g["fundno"]))).to_numpy()
        ok = ~np.isnan(w_aw)
        defs["aw"] = (g["fundno"][ok], w_aw[ok])
        # Doble ordenación (tabla 6): rendimiento pasado por encima del percentil 1-sqrt(0.1) y,
        # entre esos, actividad por debajo del percentil sqrt(0.1)
        for perf, act in product(["alpha (intercept t-stat)", "value added"], ["R2", "market beta t-stat"]):
            a = g[g[perf] > np.quantile(g[perf], 1 - np.sqrt(0.10))]
            a = a[a[act] < np.quantile(a[act], np.sqrt(0.10))]
            defs[f"doble|{perf}|{act}"] = (a["fundno"], np.ones(len(a)))
        # Ordenaciones simples (diseño 11.3): 10 % superior según una sola característica (sin machine learning) y
        # el 10 % del extremo opuesto (simple_inf), para la larga-corta
        for var, sentido in ORDENACIONES_SIMPLES:
            if var in g.columns:
                v = g[var].to_numpy(float)
                alto, bajo = v > np.quantile(v, 0.90), v < np.quantile(v, 0.10)
                mejor, peor = (alto, bajo) if sentido == "mayor" else (bajo, alto)
                defs[f"simple|{var}"] = (g["fundno"][mejor], np.ones(mejor.sum()))
                defs[f"simple_inf|{var}"] = (g["fundno"][peor], np.ones(peor.sum()))
        for nombre, (isins, w) in defs.items():
            r, w_fin = carteras.rentabilidad(isins, w, h)
            w_ini = dict(zip(isins, np.asarray(w, float) / np.sum(w))) if len(isins) else {}
            if com_out is not None and w_ini:
                er = com_t.reindex(list(w_ini)).fillna(com_t.median() if len(com_t) else 0.0).to_numpy()
                com_mes[nombre] = float(np.dot(list(w_ini.values()), er)) / 1200
            if spreads is not None and np.isfinite(r):
                prev = pesos_prev.get(nombre, {})
                spr = spreads.loc[t] if t in spreads.index else pd.Series(dtype=float)
                med = float(spr.median()) if len(spr) else 0.0
                coste = sum(abs(w_ini.get(i, 0) - prev.get(i, 0)) * 0.5 * float(spr.get(i, med) if pd.notna(spr.get(i, np.nan)) else med) / 100
                            for i in set(w_ini) | set(prev))
                r = (1 - coste) * (1 + r) - 1
            fila[nombre] = r
            if nombre in pesos_prev:
                todos = set(w_ini) | set(pesos_prev[nombre])
                turnover.setdefault(nombre, []).append(
                    sum(abs(w_ini.get(i, 0) - pesos_prev[nombre].get(i, 0)) for i in todos))
            pesos_prev[nombre] = w_fin
            if nombre.endswith("_top10") or nombre in ("ew",):
                composicion.append({"mes_tenencia": str(h), "cartera": nombre, "n_etfs": len(isins)})
        filas.append(fila)
    rets = pd.DataFrame(filas).set_index("mes")
    rets.index = pd.PeriodIndex(rets.index, freq="M")
    turn = {k: np.mean(v) for k, v in turnover.items()}
    return rets, turn, pd.DataFrame(composicion)


def series_carteras_horizonte(preds, brutas, carteras, horizonte):
    """Escenario trimestral (diseño 13): cartera formada al cierre de cada trimestre y mantenida `horizonte` meses
    (compra y mantenimiento: los pesos evolucionan con las rentabilidades y un ETF que desaparece se reparte entre
    los demás). Devuelve la rentabilidad MENSUAL de cada cartera, para evaluarla con los factores mensuales."""
    filas = {}
    tna = brutas.set_index(["mes", "fundno"])["tna"]
    mods = [m for m in MODELOS if m in preds.columns]
    for t, g in preds.groupby("mes"):
        defs = {}
        for mod in mods:
            v = g[mod].to_numpy()
            s = pesos_top(v, UMBRAL_PRINCIPAL)
            defs[f"{mod}_top10"] = (g["fundno"][s].tolist(), np.ones(s.sum()))
            s = v < np.quantile(v, 1 - UMBRAL_PRINCIPAL)
            defs[f"{mod}_bottom10"] = (g["fundno"][s].tolist(), np.ones(s.sum()))
        defs["ew"] = (g["fundno"].tolist(), np.ones(len(g)))
        w_aw = tna.reindex(list(zip([t] * len(g), g["fundno"]))).to_numpy()
        ok = ~np.isnan(w_aw)
        defs["aw"] = (g["fundno"][ok].tolist(), w_aw[ok])
        for nombre, (isins, w) in defs.items():
            for k in range(1, horizonte + 1):
                r, w_fin = carteras.rentabilidad(isins, w, t + k)
                if not np.isfinite(r):
                    break
                filas.setdefault(str(t + k), {})[nombre] = r
                isins, w = list(w_fin.keys()), np.array(list(w_fin.values()))
                if len(isins) == 0:
                    break
    rets = pd.DataFrame.from_dict(filas, orient="index").sort_index()
    rets.index = pd.PeriodIndex(rets.index, freq="M")
    return rets


def carteras_basicas(g, columnas, tna=None, t=None):
    """10 % superior (_top10) y 10 % inferior (_bottom10) según cada columna de `columnas`, una lista de (columna,
    sentido): una predicción, una característica o una señal de persistencia ('menor' invierte el orden, como la
    comisión en las ordenaciones simples). Los ETFs sin valor en esa columna no entran en esa ordenación. Con `tna`,
    también EW y AW. Mismos cortes que series_carteras."""
    defs = {}
    for col, sentido in columnas:
        h = g[np.isfinite(g[col].to_numpy(float))]
        if len(h) < 10:
            continue
        v = h[col].to_numpy(float) * (-1 if sentido == "menor" else 1)
        sup, inf = pesos_top(v, UMBRAL_PRINCIPAL), v < np.quantile(v, 1 - UMBRAL_PRINCIPAL)
        defs[f"{col}_top10"] = (h["fundno"][sup], np.ones(sup.sum()))
        defs[f"{col}_bottom10"] = (h["fundno"][inf], np.ones(inf.sum()))
    if tna is not None:
        defs["ew"] = (g["fundno"], np.ones(len(g)))
        w_aw = tna.reindex(list(zip([t] * len(g), g["fundno"]))).to_numpy()
        ok = ~np.isnan(w_aw)
        defs["aw"] = (g["fundno"][ok], w_aw[ok])
    return defs


def series_basicas(preds, brutas, carteras, columnas, diaria=False, benchmarks=True):
    """Rentabilidades de las carteras de carteras_basicas, formadas al cierre de cada mes t y mantenidas el mes t+1
    (buy-and-hold). Mensuales por defecto; con diaria=True, la serie diaria de esas mismas carteras."""
    tna = brutas.set_index(["mes", "fundno"])["tna"] if benchmarks else None
    filas, partes = [], {}
    for t, g in preds.groupby("mes"):
        defs = carteras_basicas(g, columnas, tna, t)
        fila = {"mes": str(t + 1)}
        for nombre, (isins, w) in defs.items():
            r, _ = carteras.rentabilidad(isins, w, t + 1, diaria=diaria)
            if diaria:
                partes.setdefault(nombre, []).append(r)
            else:
                fila[nombre] = r
        filas.append(fila)
    if diaria:
        return pd.DataFrame({k: pd.concat(v) for k, v in partes.items()}).sort_index()
    rets = pd.DataFrame(filas).set_index("mes")
    rets.index = pd.PeriodIndex(rets.index, freq="M")
    return rets


# ----------------------------------------------------------------------------------------------
# Paso 3: evaluación (regresiones de factores con errores Newey-West, como coeftest + NeweyWest)
# ----------------------------------------------------------------------------------------------
MODELOS_FACTORES = {
    "FF3+MOM": ["MKT", "SMB", "HML", "MOM"],
    "FF5": ["MKT", "SMB", "HML", "RMW", "CMA"],
    "FF5+MOM": ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"],
    "FF5+MOM+LIQ": ["MKT", "SMB", "HML", "RMW", "CMA", "MOM", "LIQ"],
}
# Método 2 con rentabilidades diarias: sin LIQ (solo es mensual) y con una versión de Dimson (factores del día y del
# día anterior; el alpha es el intercepto), por si algún precio va con retraso respecto a los factores
MODELOS_FACTORES_DIARIOS = {
    "FF3+MOM": ["MKT", "SMB", "HML", "MOM"],
    "FF5": ["MKT", "SMB", "HML", "RMW", "CMA"],
    "FF5+MOM": ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"],
    "FF5+MOM Dimson": ["MKT", "SMB", "HML", "RMW", "CMA", "MOM",
                       "MKT_1", "SMB_1", "HML_1", "RMW_1", "CMA_1", "MOM_1"],
}


def ols_nw(y, X, lags=NW_LAGS):
    """MCO con varianza HAC de Newey-West (núcleo de Bartlett, sin prewhitening ni ajuste de grados
    de libertad, como sandwich::NeweyWest(lag = 12, prewhite = FALSE)); p-valores con t(n-k)."""
    X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for lag in range(1, min(lags, n - 1) + 1):
        G = Xe[lag:].T @ Xe[:-lag]
        S += (1 - lag / (lags + 1)) * (G + G.T)
    B = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(B @ S @ B))
    tt = b / se
    p = 2 * stats.t.sf(np.abs(tt), n - k)
    return {"coef": b, "se": se, "t": tt, "p": p, "resid": e, "n": n}


def estrellas(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def tabla_alphas(rets, fac, columnas, exceso=True, lags=NW_LAGS, modelos=None, escala=1.0):
    """Alpha (intercepto) de cada cartera con cada modelo de factores. `escala` multiplica el alpha y su error
    (21 para pasar el alpha diario a % mensual)."""
    filas = []
    for c in columnas:
        fila = {"cartera": c}
        for mf, vars_ in (modelos or MODELOS_FACTORES).items():
            df = pd.concat([rets[c] * 100, fac], axis=1, join="inner").dropna(subset=vars_ + [c])
            y = df[c] - df["RF"] if exceso else df[c]
            r = ols_nw(y.to_numpy(), df[vars_].to_numpy(), lags)
            fila[mf] = r["coef"][0] * escala
            fila[f"{mf} (e.e.)"] = r["se"][0] * escala
            fila[f"{mf} p"] = r["p"][0]
            fila[f"{mf} n"] = r["n"]
        filas.append(fila)
    return pd.DataFrame(filas)


def formatear_alphas(t, modelos=None):
    """Alpha con estrellas y, debajo, su error estándar. Mantiene las columnas 'prueba' y 'tipo' si las hay."""
    out = []
    claves = [c for c in ("prueba", "tipo") if c in t.columns]
    for _, f in t.iterrows():
        a = {**{c: f[c] for c in claves}, "cartera": f["cartera"]}
        b = {**{c: "" for c in claves}, "cartera": ""}
        for mf in (modelos or MODELOS_FACTORES):
            a[mf] = f"{f[mf]:.3f}{estrellas(f[f'{mf} p'])}"
            b[mf] = f"({f[f'{mf} (e.e.)']:.3f})"
        out += [a, b]
    return pd.DataFrame(out)


def tabla_rendimiento(rets, fac, columnas, turn, exceso=True):
    """Tabla 5. Como build_table_5.Rmd del paper, todas las medidas (media, desviación, Sharpe, Sortino, máxima
    caída y VaR) se calculan con la rentabilidad en exceso del tipo sin riesgo. Con exceso=False (larga-corta,
    cartera de coste cero) se usa la rentabilidad tal cual."""
    filas = []
    for c in columnas:
        df = pd.concat([rets[c], fac / 100], axis=1, join="inner").dropna(subset=[c])
        x = (df[c] - df["RF"]).to_numpy() if exceso else df[c].to_numpy()
        reg = ols_nw((x * 100), (df[MODELOS_FACTORES["FF5+MOM"]] * 100).to_numpy())
        riqueza = np.cumprod(1 + x)
        dd = riqueza / np.maximum.accumulate(np.concatenate([[1.0], riqueza]))[1:] - 1
        filas.append({
            "cartera": c,
            "Media (%)": x.mean() * 100,
            "Desv. típica (%)": x.std(ddof=1) * 100,
            "Sharpe": x.mean() / x.std(ddof=1),
            "Sortino": x.mean() / np.sqrt(np.mean(np.minimum(x, 0) ** 2)),
            "Information ratio": reg["coef"][0] / np.std(reg["resid"], ddof=1),
            "Máx. drawdown (%)": -dd.min() * 100,
            "VaR 99 % (%)": -np.quantile(x, 0.01) * 100,
            "Turnover mensual": turn.get(c, np.nan),
            "Turnover anualizado": turn.get(c, np.nan) * 12,
        })
    return pd.DataFrame(filas)


def precision_predictiva(preds, lags=NW_LAGS, sin_media=False):
    """R² fuera de muestra (sobre cero, como Gu, Kelly y Xiu, 2020) y correlación de rangos mensual, con dos
    contrastes frente a la predicción de referencia (alpha 0 para todos, la hipótesis de que nadie tiene
    habilidad). En cada mes se promedia entre ETFs la diferencia de pérdidas y se contrasta su media con una t de
    Newey-West:
      - Diebold-Mariano: d = (y - ŷ)² - y². t > 0 = el modelo se equivoca MÁS que predecir 0 (bilateral).
      - Clark-West (2007): f = y² - [(y - ŷ)² - ŷ²]. Corrige el sesgo de comparar un modelo estimado con uno
        anidado sin parámetros. H1: el modelo predice mejor que 0 (unilateral).
    Con sin_media (escenario del target sin la media del mes) se compara con el alpha realizado sin la media del
    mes, que es lo que ese modelo predice."""
    p = preds.dropna(subset=[TARGET]).copy()
    if sin_media:
        p[TARGET] = p[TARGET] - p.groupby("mes")[TARGET].transform("mean")
    filas = []
    for mod in [m for m in MODELOS if m in p.columns]:
        y, f = p[TARGET], p[mod]
        ic = p.groupby("mes").apply(lambda g: stats.spearmanr(g[mod], g[TARGET]).statistic)
        r = ols_nw(ic.to_numpy(), np.empty((len(ic), 0)), lags)
        dm = ((y - f) ** 2 - y ** 2).groupby(p["mes"]).mean()
        cw = (y ** 2 - ((y - f) ** 2 - f ** 2)).groupby(p["mes"]).mean()
        r_dm = ols_nw(dm.to_numpy(), np.empty((len(dm), 0)), lags)
        r_cw = ols_nw(cw.to_numpy(), np.empty((len(cw), 0)), lags)
        filas.append({"modelo": NOMBRE[mod],
                      "R2 OOS (%)": 100 * (1 - np.sum((y - f) ** 2) / np.sum(y ** 2)),
                      "IC de Spearman medio": ic.mean(), "t-stat IC (NW)": r["t"][0],
                      "% meses IC > 0": 100 * (ic > 0).mean(),
                      "t Diebold-Mariano (>0 = peor que 0)": r_dm["t"][0], "p Diebold-Mariano": r_dm["p"][0],
                      "t Clark-West": r_cw["t"][0],
                      "p Clark-West (una cola)": stats.t.sf(r_cw["t"][0], len(cw) - 1)})
    return pd.DataFrame(filas)


def contraste_paper(tabla, dif, prueba):
    """¿Es el alpha FF5+MOM del TFG compatible con el del paper? t = (alpha TFG - alpha paper) / e.e., contraste
    unilateral (H1: el alpha del TFG es menor). Con `tabla` (tabla_alphas de las carteras) y `dif` (de las
    diferencias frente a OLS)."""
    filas = []
    for t in (tabla, dif):
        for _, f in t.iterrows():
            c = f["cartera"]
            if c not in ALPHA_PAPER:
                continue
            tt = (f["FF5+MOM"] - ALPHA_PAPER[c]) / f["FF5+MOM (e.e.)"]
            gl = f["FF5+MOM n"] - len(MODELOS_FACTORES["FF5+MOM"]) - 1
            lo, hi = stats.t.interval(0.95, gl, loc=f["FF5+MOM"], scale=f["FF5+MOM (e.e.)"])
            filas.append({"prueba": prueba, "cartera": c, "alpha TFG": f["FF5+MOM"], "e.e.": f["FF5+MOM (e.e.)"],
                          "IC 95 % inferior": lo, "IC 95 % superior": hi, "alpha paper": ALPHA_PAPER[c],
                          "t frente al paper": tt, "p (una cola)": stats.t.cdf(tt, gl)})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------------------------
AZUL = "#1f3fbf"


def figura1_correlaciones(d):
    v = [TARGET] + PRED_PAPER
    c = d[v].corr().to_numpy()
    n = len(PRED_PAPER)
    M = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if j + 1 > i:
                M[i, j] = c[i, j + 1]
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        fontsize=7.5, color="white" if abs(M[i, j]) > 0.6 else "black")
    et = [x if x.endswith("lagged") else f"{x} lagged" for x in PRED_PAPER]
    ax.set_xticks(range(n), et, rotation=90, fontsize=9)
    ax.set_yticks(range(n), ["realized alpha (target variable)"] + et[:-1], fontsize=9)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(SALIDA / "figura1_correlaciones.png", dpi=150)
    plt.close(fig)


def figura11_alpha_acumulado(rets, fac):
    series = {"RF": "rf_top10", "GB": "gb_top10", "OLS": "ols_top10", "EW": "ew", "AW": "aw"}
    colores = {"RF": "#FF69B4", "GB": "#32CD32", "OLS": "#1E90FF", "EW": "#8B0000", "AW": "#FFA500"}
    vars_ = MODELOS_FACTORES["FF5+MOM"]
    fig, ax = plt.subplots(figsize=(11, 6))
    acum = {}
    for et, c in series.items():
        df = pd.concat([rets[c] * 100, fac], axis=1, join="inner").dropna(subset=[c])
        r = ols_nw((df[c] - df["RF"]).to_numpy(), df[vars_].to_numpy())
        alpha_t = r["resid"] + r["coef"][0]
        s = pd.Series(np.cumsum(np.log(1 + alpha_t / 100)), index=df.index.to_timestamp(how="end"))
        acum[et] = s
        ax.plot(s.index, s.values, color=colores[et], lw=2)
    # etiquetas al final de cada línea, separadas para que no se solapen (como geom_label_repel)
    finales = sorted(acum.items(), key=lambda kv: kv[1].iloc[-1])
    rango = max(s.max() for s in acum.values()) - min(s.min() for s in acum.values())
    hueco, ys = rango * 0.06, []
    for _, s in finales:
        y = s.iloc[-1] if not ys else max(s.iloc[-1], ys[-1] + hueco)
        ys.append(y)
    for (et, s), y in zip(finales, ys):
        ax.annotate(et, (s.index[-1], s.iloc[-1]), xytext=(s.index[-1] + pd.Timedelta(days=25), y), color=colores[et],
                    fontsize=12, va="center", bbox=dict(boxstyle="round", fc="white", ec=colores[et]),
                    arrowprops=dict(arrowstyle="-", color=colores[et], lw=0.8))
    ax.set_xlim(right=max(s.index[-1] for s in acum.values()) + pd.Timedelta(days=110))
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("cumulative alphas")
    ax.grid(alpha=0.3)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(SALIDA / "figura11_alpha_acumulado.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(acum).to_csv(SALIDA / "figura11_alpha_acumulado.csv")


def figura10_misallocation(preds, brutas):
    """Adaptación mensual de StataCodeforFigure10.do: habilidad neta de Zhu (2018) y tamaño por decil
    de alpha predicho; recta de tamaño eficiente de Berk y Green log(Q) = habilidad neta / eta."""
    b = brutas.sort_values(["fundno", "mes"]).copy()
    b["alpha_bruto_anual"] = 12 * (b["realized_alpha"] + b["expense_ratio"] / 100 / 12)
    b["log_tna"] = np.log(b["tna"] / 1e6)
    b["log_tna_l1"] = b.groupby("fundno")["log_tna"].shift(1)
    b["a_mas_des"] = b["alpha_bruto_anual"] + ETA_ROUSSANOV * b["log_tna_l1"]
    b["habilidad_bruta"] = b.groupby("fundno")["a_mas_des"].transform(lambda s: s.expanding().mean())
    b["habilidad_neta"] = b["habilidad_bruta"] - b["expense_ratio"] / 100
    m = preds.merge(b[["mes", "fundno", "habilidad_neta", "log_tna"]], on=["mes", "fundno"], how="left")
    estilos = {"ols": ("OLS", "#d95f02", "*"), "enet": ("ENET", "#e6ab02", "s"), "gb": ("GB", "#7b3294", "+"),
               "rf": ("RF", "#4daf4a", "D")}
    filas = []
    fig, ax = plt.subplots(figsize=(8, 7))
    for mod, (et, col, mk) in estilos.items():
        m["decil"] = m.groupby("mes")[mod].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) + 1)
        g = m.dropna(subset=["habilidad_neta", "log_tna"]).groupby("decil")[["habilidad_neta", "log_tna"]].mean()
        ax.plot(g["habilidad_neta"] * 100, g["log_tna"], marker=mk, color=col, label=et, ms=8, mfc="none" if mk == "s" else col)
        filas.append(g.assign(modelo=et))
    todo = pd.concat(filas)
    y0, y1 = todo["log_tna"].min() - 1, todo["log_tna"].max() + 1
    xs = np.linspace(y0 * ETA_ROUSSANOV * 100, y1 * ETA_ROUSSANOV * 100, 50)  # recta de Berk y Green
    ax.plot(xs, xs / 100 / ETA_ROUSSANOV, color="black", lw=1.5, label="BG")
    ax.set_ylim(y0, y1)
    ax.set_xlabel("Mean net skill (in %)")
    ax.set_ylabel("Mean log size (log de TNA en millones de USD)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SALIDA / "figura10_misallocation.png", dpi=150)
    plt.close(fig)
    pd.concat(filas).to_csv(SALIDA / "figura10_misallocation.csv")


# ----------------------------------------------------------------------------------------------
# SHAP (figuras 2-9): modelos de la última ventana de estimación con los hiperparámetros elegidos
# ----------------------------------------------------------------------------------------------
def _ultima_calibracion(escenario="base"):
    cv = pd.read_csv(SALIDA / f"validacion_cruzada_{escenario}.csv")
    ult = cv[cv["mes_calibracion"] == cv["mes_calibracion"].max()]
    h = {}
    for mod in ["enet", "gb", "rf"]:
        t = ult[ult["modelo"] == mod].dropna(axis=1, how="all")
        h[mod] = t.loc[t["rmse"].idxmin()].drop(["rmse", "modelo", "mes_calibracion"]).to_dict()
    h["gb"]["max_depth"], h["gb"]["nrounds"], h["rf"]["mtry"] = int(h["gb"]["max_depth"]), int(h["gb"]["nrounds"]), int(h["rf"]["mtry"])
    return h


def _barras_importancia(ax, imp, titulo, n=None):
    imp = imp.sort_values(ascending=True)
    if n:
        imp = imp.iloc[-n:]
    ax.barh(range(len(imp)), imp.values, color=AZUL, height=0.8)
    ax.set_yticks(range(len(imp)), imp.index, fontsize=8)
    ax.set_title(titulo, fontsize=11)
    ax.set_xlabel("mean(|SHAP|)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    for s in ax.spines.values():
        s.set_visible(False)


def _media_condicional(x, v, lo, hi, nb=25, minobs=15):
    bordes = np.linspace(lo, hi, nb + 1)
    c = 0.5 * (bordes[1:] + bordes[:-1])
    idx = np.digitize(x, bordes) - 1
    med = np.array([v[idx == k].mean() if (idx == k).sum() >= minobs else np.nan for k in range(nb)])
    return c, med


def figura5_interacciones(tops):
    """Figura 5: 30 interacciones más importantes. Si un modelo no tiene interacciones (árboles de
    profundidad 1), se indica en el título en lugar de dibujar un panel vacío."""
    con = {m: t for m, t in tops.items() if t.max() > 1e-12}
    sin = [m for m, t in tops.items() if t.max() <= 1e-12]
    letras = {"gb": "(a) Gradient boosting", "rf": "(b) Random forest"}
    fig, axs = plt.subplots(len(con), 1, figsize=(11, 7.5 * len(con)), squeeze=False)
    for ax, (mod, top) in zip(axs[:, 0], con.items()):
        _barras_importancia(ax, top, letras[mod])
    if sin:
        fig.text(0.5, 0.005, " ".join(f"{letras[m]}: sin interacciones; el modelo elegido usa árboles de profundidad 1, "
                                      "así que su predicción es una suma de efectos individuales." for m in sin),
                 ha="center", fontsize=9, style="italic")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(SALIDA / "figura5_interacciones_shap.png", dpi=150)
    plt.close(fig)


def shap_figuras():
    import treeshap
    d = cargar_dataset()
    preds = leer_predicciones("base")
    ultimo = preds["mes"].max()
    train = d[(d["mes"] <= ultimo - 1) & d[TARGET].notna()]
    X, y = train[PRED_PAPER].to_numpy(float), train[TARGET].to_numpy(float)
    h = _ultima_calibracion()
    log(f"SHAP: última ventana {train['mes'].min()}-{train['mes'].max()} ({len(train):,} obs.); hiperparámetros {h}")
    ols = LinearRegression().fit(X, y)
    en = EnetEstandarizado(h["enet"]["alpha"], h["enet"]["lambda"]).fit(X, y)
    gb = _gb(h["gb"], h["gb"]["nrounds"], n_jobs=2).fit(X, y)
    rf = _rf(h["rf"]["mtry"], NTREE_RF_SHAP).fit(X, y)
    rng = np.random.default_rng(SEMILLA)
    todas = np.arange(len(X))
    obs = {"ols": todas, "enet": todas, "gb": todas,
           "rf": np.sort(rng.choice(len(X), size=min(N_SHAP_RF, len(X)), replace=False))}
    shap = {"ols": treeshap.linear_shap(ols.coef_, X, X), "enet": treeshap.linear_shap(en.coef_original, X, X)}
    t1 = time.time()
    shap["gb"], base_gb = treeshap.tree_shap(gb, X)
    log(f"  SHAP GB ({time.time() - t1:.0f} s); error de aditividad {np.abs(shap['gb'].sum(1) + base_gb - gb.predict(X)).max():.2e}")
    t1 = time.time()
    Xrf = X[obs["rf"]]
    shap["rf"], base_rf = treeshap.tree_shap(rf, Xrf)
    log(f"  SHAP RF, {len(Xrf):,} obs. aleatorias ({time.time() - t1:.0f} s); error de aditividad "
        f"{np.abs(shap['rf'].sum(1) + base_rf - rf.predict(Xrf)).max():.2e}")
    for mod, s in shap.items():
        pd.DataFrame(s, columns=PRED_PAPER).assign(mes=train["mes"].astype(str).values[obs[mod]],
                                                   fundno=train["fundno"].values[obs[mod]]) \
            .to_csv(SALIDA / f"shap_{mod}.csv.gz", index=False)

    # Figura 2: importancia (media del valor absoluto de SHAP)
    imp = pd.DataFrame({mod: np.abs(s).mean(0) for mod, s in shap.items()}, index=PRED_PAPER)
    imp.to_csv(SALIDA / "figura2_importancia.csv")
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    for ax, mod in zip(axs.flat, MODELOS):
        _barras_importancia(ax, imp[mod], NOMBRE[mod] if mod != "ols" else "OLS")
    fig.tight_layout()
    fig.savefig(SALIDA / "figura2_importancia_shap.png", dpi=150)
    plt.close(fig)

    # Figuras 3 y 4: no linealidad (dependencia SHAP) de cuatro características
    claves = ["alpha (intercept t-stat)", "value added", "market beta t-stat", "R2"]
    for num, mod in [(3, "gb"), (4, "rf")]:
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        for ax, var in zip(axs.flat, claves):
            j = PRED_PAPER.index(var)
            x, v = X[obs[mod], j], shap[mod][:, j]
            lo, hi = np.quantile(x, [0.005, 0.995])
            m = (x >= lo) & (x <= hi)
            ax.scatter(x[m], v[m], s=2, color="#8fc9a8", alpha=0.35, rasterized=True)
            c, med = _media_condicional(x[m], v[m], lo, hi)
            ax.plot(c, med, color="#1b4d2e", lw=1.8)
            ax.set_xlabel(var)
            ax.set_ylabel("SHAP values")
            ax.axhline(0, color="grey", lw=0.5)
        fig.suptitle(f"{NOMBRE[mod]}: valores SHAP frente a la característica estandarizada", fontsize=11)
        fig.tight_layout()
        fig.savefig(SALIDA / f"figura{num}_dependencia_shap_{mod}.png", dpi=150)
        plt.close(fig)

    # Figura 5: importancia de las interacciones (30 pares más importantes)
    sub = rng.choice(len(X), size=min(N_SHAP_INTERACCIONES, len(X)), replace=False)
    inter = {}
    t1 = time.time()
    inter["gb"] = np.abs(treeshap.tree_shap_interacciones(gb, X)).mean(0)
    if h["gb"]["max_depth"] == 1:   # árboles de un solo corte: sin interacciones por construcción (quita el ruido
        inter["gb"] = np.diag(np.diag(inter["gb"]))   # numérico fuera de la diagonal)
    log(f"  Interacciones SHAP GB, todas las obs. ({time.time() - t1:.0f} s)")
    t1 = time.time()
    inter["rf"] = np.abs(treeshap.tree_shap_interacciones(rf, X[sub])).mean(0)
    log(f"  Interacciones SHAP RF, {len(sub)} obs. aleatorias ({time.time() - t1:.0f} s)")
    tops = {}
    for mod in ["gb", "rf"]:
        M = inter[mod] * 2  # fuera de la diagonal x2, como el notebook del paper
        pares = pd.Series({f"({PRED_PAPER[i]}, {PRED_PAPER[j]})": M[i, j]
                           for i in range(len(PRED_PAPER)) for j in range(i + 1, len(PRED_PAPER))})
        tops[mod] = pares.sort_values(ascending=False).iloc[:30]
    pd.concat({m: t.reset_index().set_axis(["par", "importancia"], axis=1) for m, t in tops.items()}, axis=1) \
        .to_csv(SALIDA / "figura5_interacciones.csv", index=False)
    figura5_interacciones(tops)

    # Figuras 6 y 7: interacción rendimiento pasado x actividad (deciles de la característica de actividad)
    cmap = plt.get_cmap("coolwarm")
    for num, mod in [(6, "gb"), (7, "rf")]:
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        for ax, (perf, act) in zip(axs.flat, product(["alpha (intercept t-stat)", "value added"],
                                                     ["market beta t-stat", "R2"])):
            jp, ja = PRED_PAPER.index(perf), PRED_PAPER.index(act)
            x, v, a = X[obs[mod], jp], shap[mod][:, jp], X[obs[mod], ja]
            lo, hi = np.quantile(x, [0.005, 0.995])
            m = (x >= lo) & (x <= hi)
            ax.scatter(x[m], v[m], s=2, color="#8fc9a8", alpha=0.25, rasterized=True)
            dec = pd.qcut(pd.Series(a).rank(method="first"), 10, labels=False).to_numpy() + 1
            for k in range(1, 11):
                mk = m & (dec == k)
                c, med = _media_condicional(x[mk], v[mk], lo, hi, nb=15, minobs=8)
                ax.plot(c, med, color=cmap((k - 1) / 9), lw=1.4, label=f"Decile {k}")
            ax.set_xlabel(perf)
            ax.set_ylabel("SHAP values")
            ax.legend(title=act + ":", fontsize=7, title_fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(SALIDA / f"figura{num}_interaccion_rendimiento_actividad_{mod}.png", dpi=150)
        plt.close(fig)

    # Figuras 8 y 9: evolución de la importancia (por trimestre), normalizada 0-100 en cada periodo
    trimestre = train["mes"].dt.asfreq("Q").astype(str).values
    for num, mod in [(8, "gb"), (9, "rf")]:
        imp_t = pd.DataFrame(np.abs(shap[mod]), columns=PRED_PAPER).groupby(trimestre[obs[mod]]).mean()
        norm = imp_t.sub(imp_t.min(axis=1), axis=0).div(imp_t.max(axis=1) - imp_t.min(axis=1), axis=0) * 100
        norm.to_csv(SALIDA / f"figura{num}_importancia_temporal_{mod}.csv")
        fig, axs = plt.subplots(5, 4, figsize=(17, 13))
        for ax, var in zip(axs.flat, PRED_PAPER):
            ax.plot(range(len(norm)), norm[var].values, color="black", lw=1.2)
            ax.set_ylim(-5, 105)
            ax.set_title(var, fontsize=10)
            ticks = [i for i, q in enumerate(norm.index) if q.endswith("Q1")]
            ax.set_xticks(ticks, [norm.index[i][:4] for i in ticks], fontsize=8)
        for ax in axs.flat[len(PRED_PAPER):]:
            fig.delaxes(ax)
        fig.tight_layout()
        fig.savefig(SALIDA / f"figura{num}_importancia_temporal_{mod}.png", dpi=150)
        plt.close(fig)
    log("Figuras SHAP terminadas")


# ----------------------------------------------------------------------------------------------
# Evaluación completa
# ----------------------------------------------------------------------------------------------
COLS_ORDENACION = ["alpha (intercept t-stat)", "value added", "R2", "market beta t-stat", "realized alpha lagged",
                   "expense ratio"]


def con_caracteristicas(p, d):
    """Añade a las predicciones las características que usan las dobles ordenaciones y las ordenaciones simples
    (solo las que aún no tiene, así que se puede llamar más de una vez)."""
    faltan = [c for c in COLS_ORDENACION if c not in p.columns]
    return p.merge(d[["mes", "fundno"] + faltan], on=["mes", "fundno"], how="left") if faltan else p


def leer_rentabilidades(f):
    r = pd.read_csv(f, index_col=0)
    r.index = pd.PeriodIndex(r.index, freq="M")
    return r


def nombre_cartera(c):
    """'gb_top10' -> 'Gradient boosting'; 'ew' -> 'Equally weighted'."""
    return NOMBRE.get(c.split("_")[0], c)


def larga_corta(rets, corte=10):
    """Larga-corta: R(corte % superior) - R(corte % inferior) cada mes. Es una cartera de coste cero, así que su
    alpha sale de regresar esa diferencia sobre los factores sin restar el tipo sin riesgo (lo mismo que la pestaña
    DAVID con el CAPM, aquí con los cuatro modelos de factores): un solo alpha para todo el periodo."""
    mods = [m for m in ["gb", "rf", "enet", "ols"] if f"{m}_top{corte}" in rets and f"{m}_bottom{corte}" in rets]
    return pd.DataFrame({f"{m}_ls{corte}": rets[f"{m}_top{corte}"] - rets[f"{m}_bottom{corte}"] for m in mods},
                        index=rets.index)


def tabla_carteras(rets, fac, corte=10, lags=NW_LAGS, benchmarks=True, inferior=True, ls=None, modelos=None,
                   escala=1.0):
    """Alpha de las carteras de cada modelo con los cuatro modelos de factores, en tres bloques: long-only (corte %
    superior; con EW y AW si benchmarks), corte % inferior y larga-corta (superior - inferior)."""
    kw = {"lags": lags, "modelos": modelos, "escala": escala}
    mods = [m for m in ["gb", "rf", "enet", "ols"] if f"{m}_top{corte}" in rets.columns]
    cols = [f"{m}_top{corte}" for m in mods] + ([b for b in ("ew", "aw") if b in rets.columns] if benchmarks else [])
    partes = [tabla_alphas(rets, fac, cols, **kw).assign(tipo=f"Long-only ({corte} % superior)")]
    inf = [f"{m}_bottom{corte}" for m in mods if f"{m}_bottom{corte}" in rets.columns]
    if inferior and inf:
        partes.append(tabla_alphas(rets, fac, inf, **kw).assign(tipo=f"{corte} % inferior"))
    ls = larga_corta(rets, corte) if ls is None else ls
    if len(ls.columns):
        partes.append(tabla_alphas(ls, fac, ls.columns, exceso=False, **kw).assign(
            tipo=f"Larga-corta ({corte} % superior - {corte} % inferior)"))
    t = pd.concat(partes, ignore_index=True)
    t["cartera"] = t["cartera"].map(nombre_cartera)
    return t[["tipo"] + [c for c in t.columns if c != "tipo"]]


def alpha_mensual_carteras(preds, horizonte=1):
    """Método 1 de evaluación, el alpha mensual fuera de muestra. Cada mes, el alpha realizado de cada ETF (el
    target: FF5+MOM con las betas de su regresión de 12 meses anterior, así que el mes evaluado no entra en las
    betas) se promedia a pesos iguales en el 10 % superior, en el 10 % inferior y en su diferencia (larga-corta), y
    en todos los ETFs (EW). Después se toma la media de los meses, con su error de Newey-West. El método 2 es el
    de tabla_carteras: un solo alpha al final, regresando la rentabilidad mensual de la cartera sobre los factores.
    En el horizonte trimestral el alpha del trimestre se divide entre 3 para expresarlo por mes."""
    p = preds.dropna(subset=[TARGET])
    mods = [m for m in ["gb", "rf", "enet", "ols"] if m in p.columns]
    filas = []
    for t, g in p.groupby("mes"):
        y = g[TARGET].to_numpy(float) * 100 / horizonte
        fila = {"ew": y.mean()}
        for m in mods:
            v = g[m].to_numpy(float)
            sup, inf = pesos_top(v, UMBRAL_PRINCIPAL), v < np.quantile(v, 1 - UMBRAL_PRINCIPAL)
            fila[f"{m}_top10"], fila[f"{m}_bottom10"] = y[sup].mean(), y[inf].mean()
            fila[f"{m}_ls10"] = fila[f"{m}_top10"] - fila[f"{m}_bottom10"]
        filas.append(fila)
    s = pd.DataFrame(filas)
    lags = NW_LAGS_TRIM if horizonte > 1 else NW_LAGS
    bloques = [("Long-only (10 % superior)", [f"{m}_top10" for m in mods] + ["ew"]),
               ("10 % inferior", [f"{m}_bottom10" for m in mods]),
               ("Larga-corta (10 % superior - 10 % inferior)", [f"{m}_ls10" for m in mods])]
    out = []
    for tipo, cols in bloques:
        for c in cols:
            x = s[c].dropna().to_numpy()
            r = ols_nw(x, np.empty((len(x), 0)), lags)
            out.append({"tipo": tipo, "cartera": nombre_cartera(c), "alpha mensual medio (%)": r["coef"][0],
                        "e.e.": r["se"][0], "p": r["p"][0], "periodos": len(x)})
    return pd.DataFrame(out)


def formatear_alpha_mensual(t):
    out = []
    for _, f in t.iterrows():
        out.append({"prueba": f["prueba"], "tipo": f["tipo"], "cartera": f["cartera"],
                    "alpha mensual medio (%)": f"{f['alpha mensual medio (%)']:.3f}{estrellas(f['p'])}",
                    "e.e.": f"({f['e.e.']:.3f})", "periodos": f["periodos"]})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------
# Pruebas de la tutoría del 13-11-2026 que no reentrenan: método 2 diario, persistencia y aprendizaje por año
# ----------------------------------------------------------------------------------------------
def metodo2_diario(p, d, brutas, car, fac_d, prueba, simples=False):
    """Método 2 con rentabilidades DIARIAS: las mismas carteras (10 % superior, 10 % inferior, larga-corta, EW y AW),
    pero la regresión sobre los factores se hace con sus rentabilidades diarias (unos 900 días en vez de 43 meses).
    Alpha diario x 21 = % mensual; Newey-West con 21 retardos. Con `simples`, también las ordenaciones simples."""
    mods = [m for m in MODELOS if m in p.columns]
    cols = [(m, "mayor") for m in mods] + (ORDENACIONES_SIMPLES if simples else [])
    rd = series_basicas(con_caracteristicas(p, d), brutas, car, cols, diaria=True)
    rd = rd[rd.index <= fac_d.index.max()]
    kw = {"lags": NW_LAGS_DIARIO, "modelos": MODELOS_FACTORES_DIARIOS, "escala": DIAS_MES}
    partes = [tabla_carteras(rd, fac_d, **kw).assign(prueba=prueba)]
    if simples:
        vs = [v for v, _ in ORDENACIONES_SIMPLES if f"{v}_top10" in rd.columns]
        ls = pd.DataFrame({f"{v}_top10": rd[f"{v}_top10"] - rd[f"{v}_bottom10"] for v in vs})
        et = {f"{v}_{s}": (f"Menor {v}" if v == "expense ratio" else f"Mayor {v}") for v in vs for s in ("top10", "bottom10")}
        t = pd.concat([tabla_alphas(rd, fac_d, [f"{v}_top10" for v in vs], **kw).assign(tipo="Long-only (10 % mejor)"),
                       tabla_alphas(rd, fac_d, [f"{v}_bottom10" for v in vs], **kw).assign(tipo="10 % peor"),
                       tabla_alphas(ls, fac_d, ls.columns, exceso=False, **kw).assign(
                           tipo="Larga-corta (10 % mejor - 10 % peor)")], ignore_index=True)
        t["cartera"] = t["cartera"].map(et)
        partes.append(t.assign(prueba="Ordenaciones simples (sin machine learning)"))
    return pd.concat(partes, ignore_index=True), rd


def senales_persistencia(brutas):
    """Alpha realizado medio de los últimos k meses (incluido t), en % mensual, para k en PERSISTENCIA_MESES. Se
    exige al menos 2/3 de los k meses con dato."""
    ra = brutas.pivot(index="mes", columns="fundno", values="realized_alpha") * 100
    ra = ra.reindex(pd.period_range(ra.index.min(), ra.index.max(), freq="M"))
    out = None
    for k in PERSISTENCIA_MESES:
        col = f"alpha medio {k} m"
        s = ra.rolling(k, min_periods=int(np.ceil(2 * k / 3))).mean()
        s.index.name = "mes"
        s = s.reset_index().melt(id_vars="mes", var_name="fundno", value_name=col).dropna()
        out = s if out is None else out.merge(s, on=["mes", "fundno"], how="outer")
    return out


def persistencia(preds, brutas, car, fac):
    """¿Persiste el alpha? Cada mes se ordenan los ETFs (los mismos que usan los modelos) por su alpha medio de los
    últimos 1, 3, 6 y 12 meses y se forman el 10 % superior, el 10 % inferior y la larga-corta, mantenidos un mes.
    Se evalúan con los dos métodos y con Fama-MacBeth: cada mes, la pendiente del alpha de t+1 sobre el alpha
    pasado (qué parte del alpha pasado se repite) y la correlación de rangos. También sin Sector Equity, porque en
    los sectoriales la persistencia puede ser momentum de industria, que FF5+MOM no recoge."""
    sen = senales_persistencia(brutas)
    cols = [f"alpha medio {k} m" for k in PERSISTENCIA_MESES]
    p = preds[["mes", "fundno", TARGET]].merge(sen, on=["mes", "fundno"], how="left")
    est = pd.read_csv(DIR_LIMPIOS / "etf_estaticos.csv", usecols=["isin", "grupo_categoria_us"])
    sector = set(est.loc[est["grupo_categoria_us"] == "Sector Equity", "isin"])
    m2, m1, fm = [], [], []
    for universo, pu in [("Todos los ETFs", p), ("Sin Sector Equity", p[~p["fundno"].isin(sector)])]:
        rets = series_basicas(pu, brutas, car, [(c, "mayor") for c in cols], benchmarks=False)
        rets = rets[rets.index <= fac["MKT"].last_valid_index()]
        ls = pd.DataFrame({f"{c}_top10": rets[f"{c}_top10"] - rets[f"{c}_bottom10"] for c in cols})
        t = pd.concat([tabla_alphas(rets, fac, [f"{c}_top10" for c in cols]).assign(tipo="Long-only (10 % superior)"),
                       tabla_alphas(rets, fac, [f"{c}_bottom10" for c in cols]).assign(tipo="10 % inferior"),
                       tabla_alphas(ls, fac, ls.columns, exceso=False).assign(
                           tipo="Larga-corta (10 % superior - 10 % inferior)")], ignore_index=True)
        t["cartera"] = t["cartera"].str.replace("_top10", "").str.replace("_bottom10", "")
        m2.append(t.assign(prueba=universo))
        q = pu.dropna(subset=[TARGET])
        for c in cols:
            filas = []
            for _, g in q.dropna(subset=[c]).groupby("mes"):
                y, v = g[TARGET].to_numpy(float) * 100, g[c].to_numpy(float)
                sup, inf = pesos_top(v, UMBRAL_PRINCIPAL), v < np.quantile(v, 1 - UMBRAL_PRINCIPAL)
                filas.append({"sup": y[sup].mean(), "inf": y[inf].mean(), "ls": y[sup].mean() - y[inf].mean(),
                              "pend": np.polyfit(v, y, 1)[0], "ic": stats.spearmanr(v, y).statistic})
            s = pd.DataFrame(filas)
            for tipo, k in [("Long-only (10 % superior)", "sup"), ("10 % inferior", "inf"),
                            ("Larga-corta (10 % superior - 10 % inferior)", "ls")]:
                r = ols_nw(s[k].to_numpy(), np.empty((len(s), 0)))
                m1.append({"prueba": universo, "tipo": tipo, "cartera": c, "alpha mensual medio (%)": r["coef"][0],
                           "e.e.": r["se"][0], "p": r["p"][0], "periodos": len(s)})
            rp, ri = ols_nw(s["pend"].to_numpy(), np.empty((len(s), 0))), ols_nw(s["ic"].to_numpy(), np.empty((len(s), 0)))
            fm.append({"universo": universo, "señal": c, "pendiente media (alpha t+1 sobre alpha pasado)": rp["coef"][0],
                       "t pendiente (NW)": rp["t"][0], "p pendiente": rp["p"][0], "IC de Spearman medio": ri["coef"][0],
                       "t IC (NW)": ri["t"][0], "% meses IC > 0": 100 * (s["ic"] > 0).mean(), "meses": len(s)})
    m2 = pd.concat(m2, ignore_index=True)
    return m2[["prueba"] + [c for c in m2.columns if c != "prueba"]], pd.DataFrame(m1), pd.DataFrame(fm)


def aprendizaje_por_anio(preds, escenario):
    """¿Predicen mejor los modelos a medida que crece la muestra de entrenamiento? Por año de tenencia (2023-2026):
    R² fuera de muestra, correlación de rangos media y larga-corta del método 1. Y la tendencia de la correlación de
    rangos mensual (pendiente por año, con t de Newey-West): si aprenden con más datos, debería ser positiva."""
    p = preds.dropna(subset=[TARGET]).copy()
    p["año"] = (p["mes"] + 1).apply(lambda x: x.year)
    filas = []
    for mod in [m for m in MODELOS if m in p.columns]:
        ic = p.groupby("mes").apply(lambda g: stats.spearmanr(g[mod], g[TARGET]).statistic)
        ls = p.groupby("mes").apply(lambda g: 100 * (
            g.loc[pesos_top(g[mod].to_numpy(), UMBRAL_PRINCIPAL), TARGET].mean()
            - g.loc[(g[mod] < np.quantile(g[mod], 1 - UMBRAL_PRINCIPAL)).to_numpy(), TARGET].mean()))
        for anio, g in p.groupby("año"):
            meses = list(g["mes"].unique())
            y, f = g[TARGET], g[mod]
            filas.append({"escenario": escenario, "modelo": NOMBRE[mod], "periodo": str(anio), "meses": len(meses),
                          "obs. de entrenamiento (media)": g.groupby("mes")["n_train"].first().mean()
                          if "n_train" in g else np.nan,
                          "R2 OOS (%)": 100 * (1 - np.sum((y - f) ** 2) / np.sum(y ** 2)),
                          "IC de Spearman medio": ic.loc[meses].mean(), "% meses IC > 0": 100 * (ic.loc[meses] > 0).mean(),
                          "larga-corta método 1 (%)": ls.loc[meses].mean(), "t tendencia (NW)": np.nan})
        r = ols_nw(ic.to_numpy(), (np.arange(len(ic)) / 12)[:, None])
        filas.append({"escenario": escenario, "modelo": NOMBRE[mod], "periodo": "Tendencia del IC (pendiente por año)",
                      "meses": len(ic), "IC de Spearman medio": r["coef"][1], "t tendencia (NW)": r["t"][1]})
    return pd.DataFrame(filas)


def tablas_alpha_bruto(resultados, fac):
    """Alpha neto frente a alpha bruto (antes de comisiones). `resultados`: lista de (nombre, predicciones con su
    target, comisión mensual de cada fila en decimal, rentabilidades mensuales netas, comisión media de cada cartera,
    True si el target es bruto). Método 2: la rentabilidad bruta de la cartera es la neta más su comisión media
    mensual. Método 1: alpha neto = bruto - comisión / 12. Incluye la ordenación simple por comisión (la del
    principal), para ver qué parte de su señal es la propia comisión."""
    m2, m1 = [], []
    for nombre, p, com_fila, rets, com_cart, es_bruto in resultados:
        cm = com_cart.reindex(index=rets.index, columns=rets.columns)
        rets_b = rets + cm.fillna(0)
        for medida, r in [("neto", rets), ("bruto", rets_b)]:
            m2.append(tabla_carteras(r, fac).assign(prueba=f"{nombre}: alpha {medida}"))
            if not es_bruto and "simple|expense ratio" in r:
                a, b = "simple|expense ratio", "simple_inf|expense ratio"
                ls = pd.DataFrame({a: r[a] - r[b]})
                t = pd.concat([tabla_alphas(r, fac, [a]).assign(tipo="Long-only (10 % mejor)"),
                               tabla_alphas(r, fac, [b]).assign(tipo="10 % peor"),
                               tabla_alphas(ls, fac, [a], exceso=False).assign(
                                   tipo="Larga-corta (10 % mejor - 10 % peor)")], ignore_index=True)
                m2.append(t.assign(cartera="Menor expense ratio", prueba=f"Ordenación simple por comisión: alpha {medida}"))
        neto = p[TARGET] - com_fila if es_bruto else p[TARGET]
        bruto = p[TARGET] if es_bruto else p[TARGET] + com_fila
        for medida, y in [("neto", neto), ("bruto", bruto)]:
            m1.append(alpha_mensual_carteras(p.assign(**{TARGET: y})).assign(prueba=f"{nombre}: alpha {medida}"))
            if not es_bruto and "expense ratio" in p:
                q = p.assign(**{TARGET: y}).dropna(subset=[TARGET, "expense ratio"])
                s = []
                for _, g in q.groupby("mes"):
                    v, yy = g["expense ratio"].to_numpy(float), g[TARGET].to_numpy(float) * 100
                    bar, car_ = v < np.quantile(v, 0.10), v > np.quantile(v, 0.90)
                    s.append({"sup": yy[bar].mean(), "inf": yy[car_].mean(), "ls": yy[bar].mean() - yy[car_].mean()})
                s = pd.DataFrame(s)
                for tipo, k in [("Long-only (10 % mejor)", "sup"), ("10 % peor", "inf"),
                                ("Larga-corta (10 % mejor - 10 % peor)", "ls")]:
                    r = ols_nw(s[k].to_numpy(), np.empty((len(s), 0)))
                    m1.append(pd.DataFrame([{"prueba": f"Ordenación simple por comisión: alpha {medida}", "tipo": tipo,
                                             "cartera": "Menor expense ratio", "alpha mensual medio (%)": r["coef"][0],
                                             "e.e.": r["se"][0], "p": r["p"][0], "periodos": len(s)}]))
    m2 = pd.concat(m2, ignore_index=True)
    m2 = m2[["prueba"] + [c for c in m2.columns if c != "prueba"]]
    m1 = pd.concat(m1, ignore_index=True)
    return m2, m1[["prueba"] + [c for c in m1.columns if c != "prueba"]]


ESCENARIOS_EVALUAR = [
    ("cv_5fold", "Five-fold CV aleatoria (como el paper)"), ("con_etf", "Con variables de ETFs (22 predictores)"),
    ("target_sin_media", "Target sin la media del mes"),
    ("target_winsor", "Target winsorizado P1-P99 (solo entrenamiento)"),
    ("trimestral", "Horizonte trimestral (cartera de 3 meses)"),
    ("alpha_tstats_betas", "Alpha sin t-stat y t-stats de las betas"),
    ("alpha_betas", "Alpha y betas sin t-stat"),
    ("rf_1000", "Random forest con 1.000 árboles"),
    ("gb_prof2", "Gradient boosting con profundidad 2"),
    ("gb_interacciones", "Gradient boosting con profundidad 2 e interacciones rendimiento x actividad"),
    ("pocas_variables", "Modelo con 5 variables (comisión, alpha pasado, value added, R2, market beta t-stat)"),
    ("alpha_bruto", "Alpha bruto: target antes de comisiones (método 1 y precisión, en bruto)")]


def evaluar():
    fac, fuente = factores_mensuales()
    log(f"Factores: {fuente}; LIQ disponible hasta {fac['LIQ'].last_valid_index()}")
    d = cargar_dataset()
    brutas = cargar_brutas()
    figura1_correlaciones(d)
    car = Carteras("dri")
    preds = con_caracteristicas(leer_predicciones("base"), d)
    com = comisiones_mensuales(brutas)
    com_base = {}   # comisión media de cada cartera, para la prueba del alpha bruto
    rets, turn, comp = series_carteras(preds, brutas, car, comisiones=com, com_out=com_base)
    rets = rets[rets.index <= fac["MKT"].last_valid_index()]  # meses con factores publicados
    ls = larga_corta(rets)
    rets.join(ls).to_csv(SALIDA / "rentabilidades_carteras_base.csv")
    comp.to_csv(SALIDA / "numero_etfs_por_cartera.csv", index=False)
    log(f"Carteras: {len(rets)} meses de tenencia ({rets.index.min()} a {rets.index.max()})")

    # Tabla 3: long-only, 10 % inferior y larga-corta, con los cuatro modelos de factores
    principales = [f"{m}_top10" for m in ["gb", "rf", "enet", "ols"]] + ["ew", "aw"]
    t3 = tabla_carteras(rets, fac)
    t3.to_csv(SALIDA / "tabla3_alphas.csv", index=False)
    formatear_alphas(t3).to_csv(SALIDA / "tabla3_alphas_formato.csv", index=False)

    # Tabla 4: diferencia frente a OLS, en long-only y en larga-corta
    dif = pd.DataFrame({f"{nombre_cartera(c)} menos OLS": rets[c] - rets["ols_top10"]
                        for c in principales if c != "ols_top10"})
    dif_ls = pd.DataFrame({f"{nombre_cartera(c)} menos OLS": ls[c] - ls["ols_ls10"] for c in ls.columns
                           if c != "ols_ls10"})
    t4 = pd.concat([tabla_alphas(dif, fac, dif.columns, exceso=False).assign(tipo="Long-only (10 % superior)"),
                    tabla_alphas(dif_ls, fac, dif_ls.columns, exceso=False).assign(
                        tipo="Larga-corta (10 % superior - 10 % inferior)")], ignore_index=True)
    t4 = t4[["tipo"] + [c for c in t4.columns if c != "tipo"]]
    t4.to_csv(SALIDA / "tabla4_alphas_vs_ols.csv", index=False)
    formatear_alphas(t4).to_csv(SALIDA / "tabla4_alphas_vs_ols_formato.csv", index=False)

    # Tabla 5: rentabilidad y riesgo (la larga-corta, sin restar el tipo sin riesgo; su rotación es la de las dos patas)
    turn_ls = {c: turn.get(c.replace("_ls10", "_top10"), np.nan) + turn.get(c.replace("_ls10", "_bottom10"), np.nan)
               for c in ls.columns}
    t5 = pd.concat([tabla_rendimiento(rets, fac, principales, turn).assign(tipo="Long-only (10 % superior)"),
                    tabla_rendimiento(ls, fac, ls.columns, turn_ls, exceso=False).assign(
                        tipo="Larga-corta (10 % superior - 10 % inferior)")], ignore_index=True)
    t5["cartera"] = t5["cartera"].map(nombre_cartera)
    t5 = t5[["tipo"] + [c for c in t5.columns if c != "tipo"]]
    t5.to_csv(SALIDA / "tabla5_rentabilidad_riesgo.csv", index=False)

    # Tabla 6: dobles ordenaciones del paper (solo long-only: el paper no define su pata corta)
    dobles = [c for c in rets.columns if c.startswith("doble|")]
    t6 = tabla_alphas(rets, fac, dobles)
    t6["cartera"] = t6["cartera"].str.replace("doble|", "", regex=False).str.replace("|", " y ", regex=False)
    t6.to_csv(SALIDA / "tabla6_doble_ordenacion.csv", index=False)
    formatear_alphas(t6).to_csv(SALIDA / "tabla6_doble_ordenacion_formato.csv", index=False)

    # Ordenaciones simples (diseño 11.3): sin machine learning; long-only, extremo opuesto y larga-corta
    simples = [c for c in rets.columns if c.startswith("simple|")]
    et_s = {c: c.split("|", 1)[1] for c in simples}
    ls_s = pd.DataFrame({c: rets[c] - rets[c.replace("simple|", "simple_inf|")] for c in simples})
    ts = pd.concat([
        tabla_alphas(rets, fac, simples).assign(tipo="Long-only (10 % mejor)"),
        tabla_alphas(rets, fac, [c.replace("simple|", "simple_inf|") for c in simples]).assign(tipo="10 % peor"),
        tabla_alphas(ls_s, fac, simples, exceso=False).assign(tipo="Larga-corta (10 % mejor - 10 % peor)")],
        ignore_index=True)
    ts["cartera"] = ts["cartera"].str.replace("simple_inf|", "simple|", regex=False).map(et_s).map(
        lambda v: f"Menor {v}" if v == "expense ratio" else f"Mayor {v}")
    ts = ts[["tipo"] + [c for c in ts.columns if c != "tipo"]]
    ts.to_csv(SALIDA / "tabla_ordenaciones_simples.csv", index=False)
    formatear_alphas(ts).to_csv(SALIDA / "tabla_ordenaciones_simples_formato.csv", index=False)

    figura11_alpha_acumulado(rets, fac)
    figura10_misallocation(preds, brutas)

    # Robustez: cada prueba con long-only, cartera inferior y larga-corta
    rob = [tabla_carteras(rets, fac).assign(prueba="Principal")]
    for corte in (5, 20):
        rob.append(tabla_carteras(rets, fac, corte, benchmarks=False).assign(prueba=f"Cartera del {corte} %"))
    rob.append(tabla_carteras(rets, fac, lags=3).assign(prueba="Newey-West con 3 retardos"))
    car_m = Carteras("dmri")
    rets_m, _, _ = series_carteras(preds, brutas, car_m)
    rets_m = rets_m[rets_m.index <= fac["MKT"].last_valid_index()]
    rets_m.join(larga_corta(rets_m)).to_csv(SALIDA / "rentabilidades_carteras_dmri.csv")
    rob.append(tabla_carteras(rets_m, fac).assign(prueba="Rentabilidad de mercado (DMRI)"))
    # Costes de negociación (diseño 13.1, anexo): DMRI menos medio spread sobre el importe negociado. En la
    # larga-corta, la pata corta también paga el spread: R = R_sup con costes - (R_inf + coste_inf), y como
    # R_inf con costes = R_inf - coste_inf, R = R_sup con costes - (2 R_inf - R_inf con costes).
    rets_mc, _, _ = series_carteras(preds, brutas, car_m, spreads=spreads_fin_de_mes())
    rets_mc = rets_mc[rets_mc.index <= fac["MKT"].last_valid_index()]
    mods_c = [m for m in ["gb", "rf", "enet", "ols"] if f"{m}_top10" in rets_mc]
    ls_c = pd.DataFrame({f"{m}_ls10": rets_mc[f"{m}_top10"] - (2 * rets_m[f"{m}_bottom10"] - rets_mc[f"{m}_bottom10"])
                         for m in mods_c})
    rets_mc.join(ls_c).to_csv(SALIDA / "rentabilidades_carteras_dmri_costes.csv")
    rob.append(tabla_carteras(rets_mc, fac, inferior=False, ls=ls_c).assign(
        prueba="DMRI menos medio spread por compraventa (costes de negociación)"))

    # Resto de escenarios (con la precisión de sus predicciones y los contrastes de Diebold-Mariano y Clark-West)
    top10 = [f"{m}_top10" for m in ["gb", "rf", "enet", "ols"]]
    pp = precision_predictiva(preds)
    pp.to_csv(SALIDA / "precision_predictiva_base.csv", index=False)
    prec = [pp.assign(escenario="Principal")]
    am = [alpha_mensual_carteras(preds).assign(prueba="Principal")]   # método 1 de evaluación
    contr = [contraste_paper(tabla_alphas(rets, fac, top10),
                             tabla_alphas(pd.DataFrame({f"{m}-ols_top10": rets[m] - rets["ols_top10"] for m in top10[:2]}),
                                          fac, [f"{m}-ols_top10" for m in top10[:2]], exceso=False), "Principal")]
    bruto = []    # (nombre, predicciones, comisión por fila, rentabilidades, comisión por cartera, target bruto)
    for esc, nombre in ESCENARIOS_EVALUAR:
        p = leer_predicciones(esc)
        if p is None:
            log(f"  (sin predicciones del escenario {esc})")
            continue
        trimestral = ESCENARIOS[esc].get("horizonte", 1) > 1
        if trimestral:
            r_e = series_carteras_horizonte(p, brutas, car, ESCENARIOS[esc]["horizonte"])
            lags_p = NW_LAGS_TRIM
        elif ESCENARIOS[esc].get("bruto"):
            com_e = {}
            p_c = con_caracteristicas(p, d)
            r_e, _, _ = series_carteras(p_c, brutas, car, comisiones=com, com_out=com_e)
            com_e = pd.DataFrame.from_dict(com_e, orient="index")
            com_e.index = pd.PeriodIndex(com_e.index, freq="M")
            bruto.append((nombre.split(":")[0], p_c, pd.Series(com.reindex(list(zip(p_c["mes"], p_c["fundno"])))
                                                               .to_numpy() / 1200, index=p_c.index),
                          r_e[r_e.index <= fac["MKT"].last_valid_index()], com_e, True))
            lags_p = NW_LAGS
        else:
            r_e, _, _ = series_carteras(con_caracteristicas(p, d), brutas, car)
            lags_p = NW_LAGS
        r_e = r_e[r_e.index <= fac["MKT"].last_valid_index()]
        r_e.join(larga_corta(r_e)).to_csv(SALIDA / f"rentabilidades_carteras_{esc}.csv")
        rob.append(tabla_carteras(r_e, fac, benchmarks=trimestral).assign(prueba=nombre))
        pe = precision_predictiva(p, lags=lags_p, sin_media=ESCENARIOS[esc].get("target") == "sin_media")
        pe.to_csv(SALIDA / f"precision_predictiva_{esc}.csv", index=False)
        prec.append(pe.assign(escenario=nombre))
        am.append(alpha_mensual_carteras(p, ESCENARIOS[esc].get("horizonte", 1)).assign(prueba=nombre))
        if esc == "cv_5fold":
            contr.append(contraste_paper(tabla_alphas(r_e, fac, top10), tabla_alphas(
                pd.DataFrame({f"{m}-ols_top10": r_e[m] - r_e["ols_top10"] for m in top10[:2]}), fac,
                [f"{m}-ols_top10" for m in top10[:2]], exceso=False), nombre))
    # Pruebas que rehacen las variables (carpetas hermanas): se añaden aquí si ya se han ejecutado
    if SALIDA.name == "resultados_ml":
        for carpeta, fichero, esc, nombre, bench in [
                ("resultados_ml_sin_winsorizar", "rentabilidades_carteras_con_etf.csv", "con_etf",
                 "Con variables de ETFs sin winsorizar", False),
                ("resultados_ml_sin_sectoriales", "rentabilidades_carteras_base.csv", "base",
                 "Universo sin Sector Equity", True)]:
            f = SALIDA.parent / carpeta / fichero
            if not f.exists():
                log(f"  (sin resultados en {carpeta})")
                continue
            rob.append(tabla_carteras(leer_rentabilidades(f), fac, benchmarks=bench).assign(prueba=nombre))
            fp = SALIDA.parent / carpeta / f"predicciones_oos_{esc}.csv.gz"
            if fp.exists():
                p = pd.read_csv(fp)
                p["mes"] = pd.PeriodIndex(p["mes"], freq="M")
                prec.append(precision_predictiva(p).assign(escenario=nombre))
                am.append(alpha_mensual_carteras(p).assign(prueba=nombre))
    rob = pd.concat(rob, ignore_index=True)
    rob = rob[["prueba"] + [c for c in rob.columns if c != "prueba"]]
    rob.to_csv(SALIDA / "tabla_robustez.csv", index=False)
    rob_f = formatear_alphas(rob)
    rob_f.to_csv(SALIDA / "tabla_robustez_formato.csv", index=False)
    # Pruebas de las tutorías del 6-11-2026 y del 13-11-2026, junto al escenario principal
    nombres_tut = ["Principal"] + [n for e, n in ESCENARIOS_EVALUAR if e in ESCENARIOS_TUTORIA + ESCENARIOS_TUTORIA2]
    tut = rob[rob["prueba"].isin(nombres_tut)]
    tut.to_csv(SALIDA / "tabla_pruebas_tutoria.csv", index=False)
    tut_f = formatear_alphas(tut)
    tut_f.to_csv(SALIDA / "tabla_pruebas_tutoria_formato.csv", index=False)
    am = pd.concat(am, ignore_index=True)
    am = am[["prueba"] + [c for c in am.columns if c != "prueba"]]
    am.to_csv(SALIDA / "tabla_alpha_mensual.csv", index=False)
    am_f = formatear_alpha_mensual(am)
    am_f.to_csv(SALIDA / "tabla_alpha_mensual_formato.csv", index=False)
    prec = pd.concat(prec)[["escenario"] + list(pp.columns)]
    prec.to_csv(SALIDA / "tabla_precision_escenarios.csv", index=False)
    contr = pd.concat(contr)
    contr.to_csv(SALIDA / "tabla_contraste_paper.csv", index=False)

    # Quintiles de la predicción y Q5 - Q1
    mods_q = [m for m in ["gb", "rf", "enet", "ols"] if f"{m}_q1" in rets.columns]
    q5q1 = pd.DataFrame({f"{m}_q5-q1": rets[f"{m}_q5"] - rets[f"{m}_q1"] for m in mods_q})
    q = pd.concat([tabla_alphas(rets, fac, [f"{m}_q{k}" for m in mods_q for k in range(1, 6)]),
                   tabla_alphas(q5q1, fac, q5q1.columns, exceso=False)], ignore_index=True)
    q.to_csv(SALIDA / "tabla_quintiles.csv", index=False)

    # Tutoría del 13-11-2026. (1) Método 2 con rentabilidades diarias
    fac_d = factores_diarios()
    diario, rd = metodo2_diario(preds, d, brutas, car, fac_d, "Principal", simples=True)
    rd.to_csv(SALIDA / "rentabilidades_diarias_base.csv")
    diario = [diario]
    for esc, nombre in ESCENARIOS_EVALUAR:
        if esc in ESCENARIOS_TUTORIA2 and (p := leer_predicciones(esc)) is not None:
            diario.append(metodo2_diario(p, d, brutas, car, fac_d, nombre)[0])
    diario = pd.concat(diario, ignore_index=True)
    diario = diario[["prueba"] + [c for c in diario.columns if c != "prueba"]]
    diario.to_csv(SALIDA / "tabla_metodo2_diario.csv", index=False)
    diario_f = formatear_alphas(diario, MODELOS_FACTORES_DIARIOS)
    diario_f.to_csv(SALIDA / "tabla_metodo2_diario_formato.csv", index=False)
    log(f"Método 2 diario: {len(rd)} días ({rd.index.min():%Y-%m-%d} a {rd.index.max():%Y-%m-%d})")
    # (2) Persistencia del alpha
    pers2, pers1, pers_fm = persistencia(preds, brutas, car, fac)
    pers2.to_csv(SALIDA / "tabla_persistencia.csv", index=False)
    pers2_f = formatear_alphas(pers2)
    pers2_f.to_csv(SALIDA / "tabla_persistencia_formato.csv", index=False)
    pers1.to_csv(SALIDA / "tabla_persistencia_metodo1.csv", index=False)
    pers1_f = formatear_alpha_mensual(pers1)
    pers_fm.to_csv(SALIDA / "tabla_persistencia_fama_macbeth.csv", index=False)
    # (3) Aprendizaje por año: ¿mejoran las predicciones al crecer la muestra?
    apr = [aprendizaje_por_anio(preds, "Principal")]
    for esc, nombre in ESCENARIOS_EVALUAR:
        if esc in ESCENARIOS_TUTORIA2 and (p := leer_predicciones(esc)) is not None:
            apr.append(aprendizaje_por_anio(p, nombre))
    apr = pd.concat(apr, ignore_index=True)
    apr.to_csv(SALIDA / "tabla_aprendizaje_por_anio.csv", index=False)
    # (4) Alpha neto frente a bruto (antes de comisiones)
    com_b = pd.DataFrame.from_dict(com_base, orient="index")
    com_b.index = pd.PeriodIndex(com_b.index, freq="M")
    com_fila = pd.Series(com.reindex(list(zip(preds["mes"], preds["fundno"]))).to_numpy() / 1200, index=preds.index)
    br2, br1 = tablas_alpha_bruto([("Principal", preds, com_fila, rets, com_b, False)] + bruto, fac)
    br2.to_csv(SALIDA / "tabla_alpha_bruto_metodo2.csv", index=False)
    br2_f = formatear_alphas(br2)
    br2_f.to_csv(SALIDA / "tabla_alpha_bruto_metodo2_formato.csv", index=False)
    br1.to_csv(SALIDA / "tabla_alpha_bruto_metodo1.csv", index=False)
    br1_f = formatear_alpha_mensual(br1)
    log("Pruebas de la tutoría del 13-11-2026: método 2 diario, persistencia, aprendizaje por año y alpha bruto")

    hip = hiperparametros_elegidos()
    exportar_excel({"Tabla 3": formatear_alphas(t3), "Tabla 4": formatear_alphas(t4), "Tabla 5": t5.round(3),
                    "Tabla 6": formatear_alphas(t6), "Ordenaciones simples": formatear_alphas(ts),
                    "Pruebas tutoría": tut_f, "Alpha mensual (método 1)": am_f,
                    "Robustez": rob_f, "Robustez (datos)": rob.round(4),
                    "Quintiles": formatear_alphas(q), "Precisión predictiva": prec.round(4),
                    "Contraste paper": contr.round(4), "Hiperparámetros": hip,
                    "Método 2 diario": diario_f, "Persistencia (método 2)": pers2_f,
                    "Persistencia (método 1)": pers1_f, "Persistencia (Fama-MacBeth)": pers_fm.round(4),
                    "Aprendizaje por año": apr.round(4), "Alpha bruto (método 2)": br2_f,
                    "Alpha bruto (método 1)": br1_f,
                    "Rentabilidades": rets.join(ls).reset_index().assign(mes=lambda x: x["mes"].astype(str))})
    log("Evaluación terminada")


def hiperparametros_elegidos():
    filas = []
    for esc in ESCENARIOS:
        f = SALIDA / f"validacion_cruzada_{esc}.csv"
        if not f.exists():
            continue
        cv = pd.read_csv(f)
        for (mes, mod), g in cv.groupby(["mes_calibracion", "modelo"]):
            mejor = g.loc[g["rmse"].idxmin()].dropna().drop(["mes_calibracion", "modelo"])
            filas.append({"escenario": esc, "calibración": mes, "modelo": NOMBRE[mod],
                          "hiperparámetros": ", ".join(f"{k} = {v:g}" if isinstance(v, float) else f"{k} = {v}"
                                                        for k, v in mejor.drop("rmse").items()),
                          "RMSE validación": mejor["rmse"]})
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "hiperparametros_elegidos.csv", index=False)
    return t


def exportar_excel(hojas):
    from openpyxl.styles import Font
    with pd.ExcelWriter(SALIDA / "tablas_machine_learning.xlsx", engine="openpyxl") as xw:
        for nombre, t in hojas.items():
            t.to_excel(xw, sheet_name=nombre, index=False)
            ws = xw.sheets[nombre]
            for fila in ws.iter_rows():
                for c in fila:
                    c.font = Font(name="Arial", bold=c.row == 1)
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or "")) for c in col) + 2, 60)


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    accion = sys.argv[1] if len(sys.argv) > 1 else "todo"
    if accion == "entrenar":
        entrenar(sys.argv[2] if len(sys.argv) > 2 else "base")
    elif accion == "shap":
        shap_figuras()
    elif accion == "evaluar":
        evaluar()
    elif accion == "todo":
        for esc in ESCENARIOS_PRINCIPALES:
            entrenar(esc)
        shap_figuras()
        evaluar()
