"""
TFG - Diagnóstico de precios poco actualizados (stale prices) y betas de Dimson (1979)
-------------------------------------------------------------------------------------
Uso (desde la carpeta del proyecto):   python scripts/diagnostico_dimson.py      (unos minutos)

No cambia ningún resultado del TFG: solo lee resultados/datos_limpios, resultados/datos_ml y
resultados/resultados_ml, y escribe en resultados/diagnostico_dimson/.

Si el valor liquidativo de un ETF recoge con un día de retraso parte de lo que hace el mercado (acciones que
cotizan poco), la regresión del mismo día infravalora la beta y esa parte acaba en el alpha. Dimson (1979) añade
los factores del día anterior:  r(t) = a + b0'F(t) + b1'F(t-1) + e,  con beta total = b0 + b1.

1. Regresiones FF5+MOM de 12 meses de datos diarios (mínimo 210 días), como el script 2, con y sin los seis
   factores del día anterior. En el panel del machine learning: beta retardada del mercado, su t y beta total.
2. Por ETF, con toda su historia: % de ETFs con beta retardada del mercado significativa (errores de White).
3. Realized alpha con betas de Dimson frente al del TFG (correlación, diferencias) y lo mismo para el target.
4. Persistencia del realized alpha: correlación de rangos media entre el alpha de t y el de t+1, y alpha de t+1
   del 10 % con mayor alpha en t menos el del resto, con las betas del TFG y con las de Dimson.
5. Ordenación simple por realized alpha (10 % superior): alpha de la cartera con valor liquidativo (DRI) y con
   precio de bolsa (DMRI), antes y después de costes de negociación (medio spread), a partir de
   rentabilidades_carteras_base.csv, rentabilidades_carteras_dmri.csv y rentabilidades_carteras_dmri_costes.csv.
"""
import re

import numpy as np
import pandas as pd

from rutas import DATOS_LIMPIOS, DATOS_ML, FF5_DIARIO, LIQUIDEZ, MOM_DIARIO, RESULTADOS, RESULTADOS_ML

SALIDA = RESULTADOS / "diagnostico_dimson"
VENTANA_MESES = 12
MIN_DIAS_REG = 210
MIN_FRAC_DIAS_MES = 10 / 12
MIN_DIAS_ETF = 250            # apartado 2: mínimo de días por ETF
NW_LAGS = 12
INICIO_OOS, FIN_OOS = pd.Period("2023-01", "M"), pd.Period("2026-07", "M")   # meses de formación de carteras
FACTORES = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
MODELOS_FACTORES = {
    "FF3+MOM": ["MKT", "SMB", "HML", "MOM"],
    "FF5": ["MKT", "SMB", "HML", "RMW", "CMA"],
    "FF5+MOM": ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"],
    "FF5+MOM+LIQ": ["MKT", "SMB", "HML", "RMW", "CMA", "MOM", "LIQ"],
}
informe = []


def log(t=""):
    print(t, flush=True)
    informe.append(t)


def leer_ff(path, cols):
    """Igual que en el script 2: líneas 'AAAAMMDD, v1, v2...' de Ken French, en decimal."""
    filas = []
    with open(path, encoding="latin-1") as f:
        for linea in f:
            partes = [x.strip() for x in linea.strip().split(",")]
            if re.fullmatch(r"\d{8}", partes[0]) and len(partes) == len(cols) + 1:
                filas.append(partes)
    df = pd.DataFrame([x[1:] for x in filas], columns=cols).apply(pd.to_numeric, errors="coerce")
    df = df.mask(df <= -99.99) / 100.0
    df.index = pd.to_datetime([x[0] for x in filas])
    return df[~df.index.duplicated()]


def p_t(t, gl):
    """p-valor bilateral de una t de Student (scipy si está; si no, integración numérica)."""
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), gl))
    except ImportError:
        from math import gamma, pi, sqrt
        x = np.linspace(abs(t), abs(t) + 2000, 2_000_001)
        c = gamma((gl + 1) / 2) / (sqrt(gl * pi) * gamma(gl / 2))
        dens = c * (1 + x ** 2 / gl) ** (-(gl + 1) / 2)
        return float(2 * np.sum((dens[1:] + dens[:-1]) / 2 * np.diff(x)))


def estrellas(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def ols_nw(y, X=None, lags=NW_LAGS):
    """MCO con Newey-West (Bartlett, sin prewhitening), como ols_nw del script 3."""
    X = np.ones((len(y), 1)) if X is None else np.column_stack([np.ones(len(y)), X])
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
    return b[0], se[0], b[0] / se[0], p_t(b[0] / se[0], n - k), n


def regresiones_rolling(X, Y, meses, lista_meses):
    """Coeficientes y t de MCO (errores clásicos, como el script 2) en ventanas de 12 meses. Devuelve dict mes ->
    (b: N x k, t: N x k), con NaN donde hay menos de MIN_DIAS_REG días o la matriz es singular."""
    k = X.shape[1]
    filas_ok = ~np.isnan(X).any(1)
    out = {}
    for t in lista_meses[VENTANA_MESES - 1:]:
        sel = (meses >= t - (VENTANA_MESES - 1)) & (meses <= t) & filas_ok
        Xw, Yw = X[sel], Y[sel]
        M = ~np.isnan(Yw)
        ok = M.sum(0) >= MIN_DIAS_REG
        b = np.full((Y.shape[1], k), np.nan)
        tt = np.full((Y.shape[1], k), np.nan)
        if ok.any():
            M_ = M[:, ok].astype(float)
            Yw_ = np.where(M, Yw, 0.0)[:, ok]
            XtX = np.einsum("tk,tn,tl->nkl", Xw, M_, Xw, optimize=True)
            Xty = np.einsum("tk,tn->nk", Xw, Yw_, optimize=True)
            regular = np.linalg.matrix_rank(XtX) == k
            inv = np.full_like(XtX, np.nan)
            inv[regular] = np.linalg.inv(XtX[regular])
            bb = np.einsum("nkl,nl->nk", inv, Xty)
            res = (Yw_ - Xw @ bb.T) * M_
            nn = M_.sum(0)
            s2 = (res ** 2).sum(0) / (nn - k)
            se = np.sqrt(np.einsum("nkk->nk", inv) * s2[:, None])
            b[ok], tt[ok] = bb, bb / se
        out[t] = (b, tt)
    return out


def realized_alpha(rex, F, Fl, meses, lista_meses, coef, dimson):
    """Suma de los alphas diarios del mes m con las betas de la ventana que termina en m-1 (como el script 2)."""
    ra = pd.DataFrame(np.nan, index=lista_meses, columns=rex.columns)
    dias_mes = pd.Series(meses).value_counts()
    for m in lista_meses[VENTANA_MESES:]:
        sel = meses == m
        b = coef[m - 1][0]
        a_d = rex.values[sel] - F[sel] @ b[:, 1:7].T
        if dimson:
            a_d = a_d - Fl[sel] @ b[:, 7:13].T
        valid = ~np.isnan(a_d)
        suma = np.where(valid, a_d, 0.0).sum(0)
        ra.loc[m] = np.where((valid.sum(0) >= MIN_FRAC_DIAS_MES * dias_mes[m]) & ~np.isnan(b).any(1), suma, np.nan)
    return ra


def rango_corr(a, b):
    return a.rank().corr(b.rank())


def persistencia(panel, col_t, col_t1, etiqueta):
    """Correlación de rangos entre el alpha de t y el de t+1, mes a mes, y diferencia de alpha de t+1 entre el 10 %
    con mayor alpha en t y el resto (en % al mes). Medias con t de Newey-West."""
    filas = []
    for t, g in panel.dropna(subset=[col_t, col_t1]).groupby("mes"):
        if len(g) < 20:
            continue
        top = g[col_t] >= g[col_t].quantile(0.9)
        filas.append({"mes": t, "ic": rango_corr(g[col_t], g[col_t1]),
                      "dif": (g.loc[top, col_t1].mean() - g.loc[~top, col_t1].mean()) * 100})
    s = pd.DataFrame(filas)
    res = []
    for nombre, sub in [("todos los meses", s), ("meses fuera de muestra (2023-01 a 2026-07)",
                                                 s[(s["mes"] >= INICIO_OOS) & (s["mes"] <= FIN_OOS)])]:
        _, _, t_ic, _, n = ols_nw(sub["ic"].to_numpy())
        _, _, t_d, _, _ = ols_nw(sub["dif"].to_numpy())
        res.append({"betas": etiqueta, "periodo": nombre, "meses": n,
                    "correlación de rangos media": sub["ic"].mean(), "t (NW)": t_ic,
                    "% meses > 0": (sub["ic"] > 0).mean() * 100,
                    "alpha t+1: 10 % superior - resto (% al mes)": sub["dif"].mean(), "t dif (NW)": t_d})
    return res


def factores_mensuales():
    """Como el script 3 sin ficheros mensuales: diarios de Ken French compuestos a mes, en %, y LIQ."""
    d5 = leer_ff(FF5_DIARIO, ["MKT", "SMB", "HML", "RMW", "CMA", "RF"])
    d = d5.join(leer_ff(MOM_DIARIO, ["MOM"]), how="inner")
    g = d.groupby(d.index.to_period("M"))
    comp = lambda s: (1 + s).prod() - 1  # noqa: E731
    f = pd.DataFrame({"RF": g["RF"].apply(comp),
                      "MKT": g.apply(lambda x: (1 + x["MKT"] + x["RF"]).prod() - 1) - g["RF"].apply(comp),
                      **{c: g[c].apply(comp) for c in ["SMB", "HML", "RMW", "CMA", "MOM"]}})
    liq = pd.read_csv(LIQUIDEZ, sep=r"\s+", comment="%", header=None,
                      names=["mes", "nivel", "innov", "negociado"], dtype={"mes": str})
    liq.index = pd.PeriodIndex(liq["mes"], freq="M")
    f["LIQ"] = liq["innov"]
    return f * 100


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    log("# Diagnóstico de precios poco actualizados y betas de Dimson\n")
    ff5 = leer_ff(FF5_DIARIO, ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"])
    fac = ff5.join(leer_ff(MOM_DIARIO, ["mom"]), how="inner")
    est = pd.read_csv(DATOS_LIMPIOS / "etf_estaticos.csv").set_index("isin")
    univ = est.index[est["universo_principal"] == 1]
    p = pd.read_csv(DATOS_LIMPIOS / "panel_diario.csv.gz", usecols=["isin", "fecha", "dri"], parse_dates=["fecha"])
    p = p[p["isin"].isin(univ)]
    fac = fac[(fac.index >= p["fecha"].min()) & (fac.index <= p["fecha"].max())]
    dias = fac.index
    dri = p.pivot(index="fecha", columns="isin", values="dri").reindex(index=dias, columns=univ)
    rex = (dri / dri.shift(1) - 1).sub(fac["rf"], axis=0)
    F = fac[FACTORES].to_numpy()
    Fl = fac[FACTORES].shift(1).to_numpy()              # factores del día hábil anterior
    meses = dias.to_period("M")
    lista_meses = pd.period_range(meses.min(), meses.max(), freq="M")
    uno = np.ones((len(dias), 1))
    log(f"- {len(univ)} ETFs, {len(dias)} días ({dias.min().date()} a {dias.max().date()})")

    # 1. Regresiones rolling, con y sin Dimson
    coef_std = regresiones_rolling(np.hstack([uno, F]), rex.to_numpy(), meses, lista_meses)
    coef_dim = regresiones_rolling(np.hstack([uno, F, Fl]), rex.to_numpy(), meses, lista_meses)
    bru = pd.read_csv(DATOS_ML / "caracteristicas_brutas.csv.gz", usecols=["mes", "isin", "target", "realized_alpha"])
    bru["mes"] = pd.PeriodIndex(bru["mes"], freq="M")
    pos = {i: j for j, i in enumerate(univ)}
    filas = []
    for t, g in bru.groupby("mes"):
        j = g["isin"].map(pos).to_numpy()
        bs, ts = coef_std[t]
        bd, td = coef_dim[t]
        filas.append(pd.DataFrame({
            "mes": t, "isin": g["isin"].to_numpy(),
            "beta_mercado_tfg": bs[j, 1], "beta_mercado_mismo_dia": bd[j, 1], "beta_mercado_dia_anterior": bd[j, 7],
            "t_beta_mercado_dia_anterior": td[j, 7],
            **{f"t_{f}_dia_anterior": td[j, 7 + i] for i, f in enumerate(FACTORES) if i > 0}}))
    b = pd.concat(filas, ignore_index=True)
    b["beta_mercado_total_dimson"] = b["beta_mercado_mismo_dia"] + b["beta_mercado_dia_anterior"]
    b = b.dropna(subset=["beta_mercado_dia_anterior"])
    log("\n## 1. Ventanas de 12 meses del panel del machine learning (ETF-mes)")
    log(f"- ETF-mes con regresión de Dimson: {len(b):,}")
    log(f"- Beta del mercado del día anterior: media {b['beta_mercado_dia_anterior'].mean():.3f}, "
        f"mediana {b['beta_mercado_dia_anterior'].median():.3f}")
    log(f"- Significativa al 5 %: positiva en el {(b['t_beta_mercado_dia_anterior'] > 1.96).mean():.1%} de los "
        f"ETF-mes y negativa en el {(b['t_beta_mercado_dia_anterior'] < -1.96).mean():.1%} (por azar, ~2,5 % cada una)")
    log(f"- Beta del mercado media: {b['beta_mercado_tfg'].mean():.3f} con la regresión del TFG y "
        f"{b['beta_mercado_total_dimson'].mean():.3f} con Dimson (mismo día + día anterior)")
    for f in FACTORES[1:]:
        log(f"- {f} del día anterior: |t| > 1,96 en el {(b[f't_{f}_dia_anterior'].abs() > 1.96).mean():.1%} de los ETF-mes")

    # 2. Por ETF, toda la historia (errores de White)
    Xd = np.hstack([uno, F, Fl])
    filas_ok = ~np.isnan(Xd).any(1)
    res_etf = []
    for i in univ:
        y = rex[i].to_numpy()
        m = filas_ok & ~np.isnan(y)
        if m.sum() < MIN_DIAS_ETF:
            continue
        X, yy = Xd[m], y[m]
        XtXi = np.linalg.pinv(X.T @ X)
        bb = XtXi @ X.T @ yy
        e = yy - X @ bb
        V = XtXi @ ((X * e[:, None] ** 2).T @ X) @ XtXi
        res_etf.append({"isin": i, "nombre": est.loc[i].get("nombre", ""), "dias": int(m.sum()),
                        "beta_mercado_mismo_dia": bb[1], "beta_mercado_dia_anterior": bb[7],
                        "t_white_dia_anterior": bb[7] / np.sqrt(V[7, 7])})
    e_ = pd.DataFrame(res_etf)
    log(f"\n## 2. Por ETF, con toda su historia (≥ {MIN_DIAS_ETF} días; errores de White)")
    log(f"- ETFs: {len(e_)}")
    log(f"- Beta del mercado del día anterior significativa al 5 %: positiva en el "
        f"{(e_['t_white_dia_anterior'] > 1.96).mean():.1%} y negativa en el {(e_['t_white_dia_anterior'] < -1.96).mean():.1%}")
    log(f"- Mediana de la beta del día anterior: {e_['beta_mercado_dia_anterior'].median():.3f} "
        f"(mediana de la del mismo día: {e_['beta_mercado_mismo_dia'].median():.3f})")
    sig = e_[e_["t_white_dia_anterior"] > 1.96]
    if len(sig):
        log(f"- En los ETFs con beta retardada significativa y positiva, mediana de la beta del día anterior: "
            f"{sig['beta_mercado_dia_anterior'].median():.3f}")

    # 3. Realized alpha y target con Dimson
    ra_std = realized_alpha(rex, F, Fl, meses, lista_meses, coef_std, dimson=False)
    ra_dim = realized_alpha(rex, F, Fl, meses, lista_meses, coef_dim, dimson=True)
    def largo(df, nombre, desplazar=0):
        x = df.rename_axis(index="mes", columns="isin").reset_index().melt(id_vars="mes", value_name=nombre)
        x["mes"] = x["mes"] - desplazar                  # desplazar = 1: alpha de t+1 en la fila de t
        return x.dropna(subset=[nombre])

    pan = bru.copy()
    for df, nombre, d in [(ra_std, "ra_std", 0), (ra_dim, "ra_dim", 0), (ra_std, "tg_std", 1), (ra_dim, "tg_dim", 1)]:
        pan = pan.merge(largo(df, nombre, d), on=["mes", "isin"], how="left")
    ok = pan.dropna(subset=["realized_alpha", "ra_std"])
    log("\n## 3. Realized alpha y target con las betas de Dimson")
    log(f"- Control: realized alpha recalculado frente al del script 2: correlación "
        f"{ok['realized_alpha'].corr(ok['ra_std']):.6f}, diferencia máxima {(ok['realized_alpha'] - ok['ra_std']).abs().max():.2e}")
    for c_std, c_dim, nombre in [("ra_std", "ra_dim", "Realized alpha (mes t)"), ("tg_std", "tg_dim", "Target (mes t+1)")]:
        q = pan.dropna(subset=[c_std, c_dim])
        log(f"- {nombre}: {len(q):,} ETF-mes; correlación TFG-Dimson {q[c_std].corr(q[c_dim]):.3f}; "
            f"correlación de rangos media por mes {q.groupby('mes')[[c_std, c_dim]].apply(lambda g: rango_corr(g[c_std], g[c_dim])).mean():.3f}; "
            f"media {q[c_std].mean() * 100:.3f} % frente a {q[c_dim].mean() * 100:.3f} %; desviación "
            f"{q[c_std].std() * 100:.2f} % frente a {q[c_dim].std() * 100:.2f} %; diferencia absoluta media "
            f"{(q[c_std] - q[c_dim]).abs().mean() * 100:.3f} puntos")

    # 4. Persistencia
    pers = pd.DataFrame(persistencia(pan, "ra_std", "tg_std", "TFG") + persistencia(pan, "ra_dim", "tg_dim", "Dimson"))
    log("\n## 4. Persistencia del realized alpha de un mes al siguiente (panel del machine learning)")
    for _, f in pers.iterrows():
        log(f"- Betas {f['betas']}, {f['periodo']} ({f['meses']} meses): correlación de rangos media "
            f"{f['correlación de rangos media']:.3f} (t {f['t (NW)']:.2f}; positiva el {f['% meses > 0']:.0f} % de los meses); "
            f"alpha de t+1 del 10 % superior menos el resto {f['alpha t+1: 10 % superior - resto (% al mes)']:.3f} % "
            f"(t {f['t dif (NW)']:.2f})")

    # 5. Ordenación simple por realized alpha: DRI frente a DMRI
    log("\n## 5. Cartera del 10 % con mayor realized alpha: valor liquidativo (DRI) frente a precio de bolsa (DMRI)")
    fm = factores_mensuales()
    col = "simple|realized alpha lagged"
    filas5 = []
    for nombre, fichero in [("DRI (valor liquidativo)", "rentabilidades_carteras_base.csv"),
                            ("DMRI (precio de bolsa)", "rentabilidades_carteras_dmri.csv"),
                            ("DMRI menos medio spread por compraventa", "rentabilidades_carteras_dmri_costes.csv")]:
        f_ = RESULTADOS_ML / fichero
        if not f_.exists():
            log(f"- No está {fichero}: se omite")
            continue
        r = pd.read_csv(f_, index_col=0)
        if col not in r.columns:
            log(f"- {fichero} no tiene la columna '{col}': se omite")
            continue
        r.index = pd.PeriodIndex(r.index, freq="M")
        fila = {"rentabilidad": nombre}
        for mf, vs in MODELOS_FACTORES.items():
            df = pd.concat([r[col] * 100, fm], axis=1, join="inner").dropna(subset=vs + [col])
            a, se, _, pv, n = ols_nw((df[col] - df["RF"]).to_numpy(), df[vs].to_numpy())
            fila[mf] = f"{a:.3f}{estrellas(pv)} ({se:.3f}; {n} meses)"
        filas5.append(fila)
        log(f"- {nombre}: " + "; ".join(f"{mf} {fila[mf]}" for mf in MODELOS_FACTORES))
    log("\nAlpha mensual en %, error estándar de Newey-West (12 retardos) entre paréntesis. * p<0,10; ** p<0,05; *** p<0,01.")

    b.to_csv(SALIDA / "betas_dimson_etf_mes.csv.gz", index=False)
    e_.to_csv(SALIDA / "betas_dimson_por_etf.csv", index=False)
    pers.to_csv(SALIDA / "persistencia_realized_alpha.csv", index=False)
    pd.DataFrame(filas5).to_csv(SALIDA / "ordenacion_realized_alpha_dri_dmri.csv", index=False)
    (SALIDA / "informe_dimson.md").write_text("\n".join(informe), encoding="utf-8")
    log(f"\nResultados en {SALIDA}")


if __name__ == "__main__":
    main()
