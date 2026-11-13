"""
Valores SHAP exactos (TreeSHAP path-dependent) para RandomForestRegressor y
GradientBoostingRegressor de scikit-learn y para XGBRegressor de xgboost, y valores SHAP
de modelos lineales.

Reproduce lo que hacen los notebooks del paper con shap.TreeExplainer /
fasttreeshap.TreeExplainer(algorithm="v1") y shap.Explainer(modelo_lineal, X).
Para los árboles de scikit-learn el núcleo está en treeshap.c (se compila automáticamente
la primera vez). Para xgboost se usa el TreeSHAP que trae el propio paquete
(pred_contribs y pred_interactions), que aplica el mismo algoritmo.
"""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent
_SO = _DIR / "libtreeshap_c.so"  # nombre distinto del módulo para que Python no lo confunda


def _lib():
    src = _DIR / "treeshap.c"
    if not _SO.exists() or _SO.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(_SO)], check=True)
    lib = ctypes.CDLL(str(_SO))
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    for name in ("shap_values", "shap_interactions"):
        f = getattr(lib, name)
        f.argtypes = [ctypes.c_int, ip, ip, ip, ip, ip, dp, dp, dp, dp, ctypes.c_int, ctypes.c_int, ctypes.c_double, dp]
        f.restype = None
    return lib


def _empaquetar(arboles):
    """Concatena los arrays de varios árboles de sklearn en arrays planos."""
    offs, left, right, feat, thr, val, cov, maxd = [0], [], [], [], [], [], [], []
    for t in arboles:
        n = t.node_count
        left.append(t.children_left.astype(np.int32))
        right.append(t.children_right.astype(np.int32))
        feat.append(np.where(t.feature < 0, 0, t.feature).astype(np.int32))
        thr.append(t.threshold.astype(np.float64))
        val.append(t.value[:, 0, 0].astype(np.float64))
        cov.append(t.weighted_n_node_samples.astype(np.float64))
        maxd.append(t.max_depth)
        offs.append(offs[-1] + n)
    c = np.concatenate
    return (np.array(offs, np.int32), np.array(maxd, np.int32), c(left), c(right), c(feat), c(thr), c(val), c(cov))


def _arboles_y_escala(modelo):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    if isinstance(modelo, RandomForestRegressor):
        arboles = [e.tree_ for e in modelo.estimators_]
        escala = 1.0 / len(arboles)
        base = float(np.mean([t.value[0, 0, 0] for t in arboles]))
    elif isinstance(modelo, GradientBoostingRegressor):
        arboles = [e[0].tree_ for e in modelo.estimators_]
        escala = float(modelo.learning_rate)
        base = float(modelo._raw_predict_init(np.zeros((1, modelo.n_features_in_)))[0, 0]) + \
            escala * float(np.sum([t.value[0, 0, 0] for t in arboles]))
    else:
        raise TypeError(type(modelo))
    return arboles, escala, base


def _X(X):
    # Los árboles de sklearn comparan en float32
    return np.ascontiguousarray(np.asarray(X, dtype=np.float32).astype(np.float64))


def _lib_o_none():
    """La librería en C, o None si no se puede compilar (por ejemplo, en Windows sin gcc)."""
    try:
        return _lib()
    except Exception:  # noqa: BLE001
        return None


def _es_xgboost(modelo):
    return hasattr(modelo, "get_booster")


def _xgb_predict(modelo, X, **opciones):
    """TreeSHAP de xgboost: pred_contribs -> N x (M+1); pred_interactions -> N x (M+1) x (M+1).
    La última columna (y fila) es el término de sesgo (valor esperado del modelo)."""
    import xgboost as xgb
    d = xgb.DMatrix(np.ascontiguousarray(np.asarray(X, dtype=np.float64)))
    return np.asarray(modelo.get_booster().predict(d, **opciones), dtype=np.float64)


def tree_shap(modelo, X):
    """Devuelve (phi N x M, valor esperado). Si no se puede compilar treeshap.c, usa el paquete
    shap (pip install shap), que aplica exactamente el mismo algoritmo."""
    if _es_xgboost(modelo):
        c = _xgb_predict(modelo, X, pred_contribs=True)
        return c[:, :-1], float(c[0, -1])
    arboles, escala, base = _arboles_y_escala(modelo)
    X = _X(X)
    N, M = X.shape
    lib = _lib_o_none()
    if lib is None:
        import shap
        return np.asarray(shap.TreeExplainer(modelo).shap_values(X)), base
    phi = np.zeros((N, M))
    lib.shap_values(len(arboles), *_empaquetar(arboles), X, N, M, escala, phi)
    return phi, base


def tree_shap_interacciones(modelo, X):
    """Valores de interacción SHAP N x M x M (diagonal = efecto principal)."""
    if _es_xgboost(modelo):
        return _xgb_predict(modelo, X, pred_interactions=True)[:, :-1, :-1]
    arboles, escala, _ = _arboles_y_escala(modelo)
    X = _X(X)
    N, M = X.shape
    lib = _lib_o_none()
    if lib is None:
        import shap
        return np.asarray(shap.TreeExplainer(modelo).shap_interaction_values(X))
    out = np.zeros((N, M, M))
    lib.shap_interactions(len(arboles), *_empaquetar(arboles), X, N, M, escala, out)
    return out


def linear_shap(coef, X, X_fondo):
    """shap.Explainer(modelo_lineal, X_fondo): phi_j = b_j (x_j - media_fondo_j)."""
    return (np.asarray(X) - np.asarray(X_fondo).mean(0)) * np.asarray(coef)
