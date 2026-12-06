"""
TFG - Predicción y selección de ETFs activos con Machine Learning
Script 2: variable objetivo y predictores (adaptación de la sección 2.3 de DeMiguel et al., 2023)
-------------------------------------------------------------------------------------------------
Proyecto completo: lee resultados/datos_limpios/ y datos_entrada/ y escribe en resultados/datos_ml/ (rutas.py).
Entradas: carpeta datos_limpios/ (salida del script 1) y ficheros diarios de Ken French
          (F-F_Research_Data_5_Factors_2x3_daily.csv, F-F_Momentum_Factor_daily.csv).

Qué hace (frecuencia MENSUAL en lugar de anual, ver diseño metodológico):
  1. Regresión FF5+MOM rolling de 12 meses de datos diarios (mín. 210 días) al cierre de cada mes t:
     betas, t-stats (alpha y 6 betas) y R².
  2. Realized alpha del mes m: alphas diarios con las betas de la ventana que termina en m-1,
     sumados dentro del mes (como el código del paper; opción: composición geométrica). El TARGET de las características de t es el realized alpha de t+1.
  3. Resto de características: flows (winsorizados P1-P99), volatilidad de flows (12 m, mín. 10),
     value added, TNA, expense ratio y turnover (la memoria anual del año A se usa desde abril de A+1, cuando ya
     es pública; el turnover no se winsoriza, como en el paper), age, manager tenure,
     y el bloque ETF (spread, |premium/discount|, volatilidad del premium/discount, dummies). Las tres
     variables continuas del bloque ETF se winsorizan cada mes al 1 % y al 99 %, igual que los flows
     (WINSORIZAR_ETF = False para la prueba de robustez sin winsorizar).
  4. Universo elegible en cada t (filtros dinámicos): universo_principal, vivo al cierre de t,
     edad >= 12 meses, TNA >= 5 M USD alcanzado alguna vez hasta t, Equity % > 70, regresión válida.
     (Versión 9, tutoría: sin filtro de cortos ni apalancamiento; esos ETFs se identifican por el nombre en
     el script 1.)
  5. Estandarización cross-sectional mes a mes (media 0, desv. 1) y missing = 0, como el paper.
     Las dummies no se estandarizan. El target NO se estandariza.
  Versión 10 (tutoría del 6-11-2026): el expense ratio y el turnover anuales iguales a 0 pasan a dato faltante
  (también en el value added), y se añaden el alpha y las seis betas de la regresión de 12 meses SIN t-stat, que
  solo usan las pruebas alpha_tstats_betas y alpha_betas del script 3.

Salidas (carpeta datos_ml/):
  dataset_ml.csv.gz              formato del paper (scaled_annual_data_JFE): Date (mes del target), fundno,
                                 'realized alpha' (target) + 17 predictores + 5 ETF + alpha y 6 betas
                                 sin t-stat (pruebas), estandarizados
  caracteristicas_brutas.csv.gz  mismas filas con los valores sin estandarizar (descriptivos, auditoría)
  tabla1_descriptivos.csv        equivalente a la Tabla 1 del paper
  correlaciones.csv / .png       equivalente a la Fig. 1 del paper (el PNG lo dibuja figura_correlaciones())
  muestra_por_mes.csv            nº de ETFs elegibles y con target por mes
  revision_tutor.xlsx            para el tutor: percentiles (P5-P95) de todas las variables, panel sin estandarizar
                                 y tabla de betas de todas las regresiones rolling (ventana, días, betas, t-stats, R²)
  informe_variables.md           recuento de cada paso y controles
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ============================== CONFIGURACIÓN ==============================
# Rutas del proyecto completo (scripts/rutas.py): resultados/datos_limpios/ -> resultados/datos_ml/
from rutas import DATOS_LIMPIOS, DATOS_ML, FF5_DIARIO, MOM_DIARIO  # noqa: E402

DATOS = DATOS_LIMPIOS
FF5_FILE = FF5_DIARIO
MOM_FILE = MOM_DIARIO
OUT = DATOS_ML

VENTANA_MESES = 12          # ventana de la regresión factorial (datos diarios)
MIN_DIAS_REG = 210          # mínimo de días válidos en la ventana (~83 %, como 30/36 del paper)
MIN_FRAC_DIAS_MES = 10 / 12 # mínimo de días válidos en el mes para el realized alpha (análogo a 10/12 meses)
MIN_MESES_VOLFLOWS = 10     # volatilidad de flows: mínimo de meses válidos en 12
EDAD_MIN_MESES = 12
TNA_MIN = 5e6
EQUITY_MIN = 70.0
WINSOR = (0.01, 0.99)
AGREGACION_ALPHA = "suma"   # como el código del paper: alpha6_1mo_12m = suma de alphas (media x 12).
                            # Alternativa: "geometrica" (composición de los alphas diarios)
WINSORIZAR_TURNOVER = False # el paper (scaled_annual_data_JFE) solo winsoriza los flows
# "Vivo al cierre del mes t": sin fecha de baja o con fecha de baja (Obsolete Date) POSTERIOR al último día hábil
# de t, y con al menos un DRI en el mes. La fecha de baja ya es pasada en t, así que no es información futura.
PRIMER_MES = "2021-01"      # primer mes con las 17 características (el realized alpha de t exige la regresión de t-1)
EQUITY_FFILL_MESES = 12     # el último Equity % disponible sigue siendo válido como máximo 12 meses
WINSORIZAR_ETF = os.environ.get("WINSORIZAR_ETF", "1") != "0"   # spread y premium/discount: P1-P99 cada mes
                            # (tutoría; como los flows del paper). WINSORIZAR_ETF=0 -> robustez sin winsorizar
MES_DISPONIBLE_ANUAL = 4    # el expense ratio y el turnover de la memoria anual del año A se usan desde ABRIL de A+1.
                            # Las memorias se envían a los partícipes en los 60 días siguientes al cierre del ejercicio
                            # (Rule 30e-1 de la SEC) y se registran en la SEC en los 10 días siguientes (Form N-CSR):
                            # un ejercicio que cierra el 31-12 es público, como tarde, a mediados de marzo. Supuesto:
                            # Morningstar fecha cada dato anual con el año en que cierra el ejercicio.
                            # Entre enero y marzo se usa la memoria de hace dos años. (1 = regla anterior: desde enero)
EXCLUIR_SECTORIALES = os.environ.get("EXCLUIR_SECTORIALES", "0") == "1"   # robustez del diseño (13.1): universo
                            # sin los ETFs de Sector Equity (FF5+MOM no recoge efectos de industria)
CERO_ES_MISSING = True      # tutoría (6-11-2026): un expense ratio o un turnover anual de 0 en un ETF activo no es
                            # creíble -> dato faltante (también en el value added). Como con cualquier faltante, se
                            # usa entonces la memoria anual anterior si la hay.
USAR_ER_FOLLETO = False     # el Prospectus Net Expense Ratio descargado es el VALOR ACTUAL (2026), no el del
                            # lanzamiento: usarlo para años anteriores sería look-ahead. Solo se activaría con
                            # una serie histórica del folleto.

FACTORES = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
BASE = ["realized_alpha", "flows", "value_added", "vol_flows", "tna", "expense_ratio", "age",
        "manager_tenure", "turnover", "alpha_tstat", "mkt_beta_tstat", "rmw_beta_tstat", "cma_beta_tstat",
        "smb_beta_tstat", "hml_beta_tstat", "mom_beta_tstat", "r2"]
ETF_CONT = ["spread_medio", "prem_disc_abs_medio", "prem_disc_vol"]
# Pruebas de la tutoría (6-11-2026): alpha y betas de la regresión de 12 meses SIN t-stat (en la literatura se usan
# las betas). No entran en el escenario principal; los escenarios alpha_tstats_betas y alpha_betas las eligen.
REG_EXTRA = ["alpha_reg", "mkt_beta", "smb_beta", "hml_beta", "rmw_beta", "cma_beta", "mom_beta"]
ETF_DUMMY = ["semitransparente", "convertido"]
NOMBRES = {  # etiquetas en castellano para tablas y figura
    "realized_alpha": "realized alpha", "flows": "flows", "value_added": "value added",
    "vol_flows": "volatilidad flows", "tna": "TNA", "expense_ratio": "expense ratio", "age": "age",
    "manager_tenure": "manager tenure", "turnover": "turnover", "alpha_tstat": "alpha t-stat",
    "mkt_beta_tstat": "market beta t-stat", "rmw_beta_tstat": "profitab. beta t-stat",
    "cma_beta_tstat": "invest. beta t-stat", "smb_beta_tstat": "size beta t-stat",
    "hml_beta_tstat": "value beta t-stat", "mom_beta_tstat": "momentum beta t-stat", "r2": "R²",
    "spread_medio": "spread medio", "prem_disc_abs_medio": "|prem/disc| medio",
    "prem_disc_vol": "volatilidad prem/disc", "semitransparente": "semitransparente",
    "convertido": "convertido", "target": "target: realized alpha t+1",
    "alpha_reg": "alpha (intercepto)", "mkt_beta": "market beta", "smb_beta": "size beta", "hml_beta": "value beta",
    "rmw_beta": "profitab. beta", "cma_beta": "invest. beta", "mom_beta": "momentum beta",
}
# ===========================================================================

informe = []
control = {}


def log(t=""):
    print(t)
    informe.append(t)


def leer_ff(path, cols):
    """Lee un fichero de Ken French: solo las líneas 'AAAAMMDD, v1, v2...' (las cabeceras y notas se ignoran)."""
    filas = []
    with open(path, encoding="latin-1") as f:
        for linea in f:
            partes = [x.strip() for x in linea.strip().split(",")]
            if re.fullmatch(r"\d{8}", partes[0]) and len(partes) == len(cols) + 1:
                filas.append(partes)
    df = pd.DataFrame([x[1:] for x in filas], columns=cols).apply(pd.to_numeric, errors="coerce")
    df = df.mask(df <= -99.99) / 100.0                    # -99.99 = missing; % -> decimal
    df.index = pd.to_datetime([x[0] for x in filas])
    return df[~df.index.duplicated()]


def winsor_cs(x, lo=WINSOR[0], hi=WINSOR[1]):
    """Winsorización cross-sectional por fila (mes) de un DataFrame mes x ETF."""
    q = x.quantile([lo, hi], axis=1)
    return x.clip(lower=q.loc[lo], upper=q.loc[hi], axis=0)


def tenure_media(historial, fin_mes):
    """Años medios de permanencia de los gestores activos a fin de mes (Manager History de Morningstar)."""
    if not isinstance(historial, str):
        return np.nan
    anios = []
    for ini, fin in re.findall(r"\[(\d{4}-\d{2}-\d{2}) -- (\d{4}-\d{2}-\d{2})?\]", historial):
        ini = pd.Timestamp(ini)
        fin = pd.Timestamp(fin) if fin else None
        if ini <= fin_mes and (fin is None or fin >= fin_mes):
            anios.append((fin_mes - ini).days / 365.25)
    return float(np.mean(anios)) if anios else np.nan


def figura_correlaciones(corr, destino):
    """Equivalente a la Fig. 1 del paper: triángulo superior de correlaciones con el valor en cada celda."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, ink2, fondo = "#0b0b0b", "#52514e", "#fcfcfb"
    cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#2a78d6", "#f0efec", "#e34948", "#a32c2b"])
    filas, cols = list(corr.index[:-1]), list(corr.columns[1:])
    etiqueta = dict(NOMBRES, target="realized alpha t+1 (target)")
    fig, ax = plt.subplots(figsize=(13, 11.5), facecolor=fondo)
    ax.set_facecolor(fondo)
    for i, fi in enumerate(filas):
        for j, cj in enumerate(cols):
            if j + 1 <= i:
                continue
            v = corr.loc[fi, cj]
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, color=cmap((v + 1) / 2), lw=0))
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if abs(v) >= 0.55 else ink, fontweight="bold" if abs(v) >= 0.3 else "normal")
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(filas), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels([etiqueta[c] for c in cols], rotation=90, fontsize=8.5, color=ink)
    ax.set_yticks(np.arange(len(filas)) + 0.5)
    ax.set_yticklabels([etiqueta[f] for f in filas], fontsize=8.5, color=ink)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)), ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, colors=ink2, length=0)
    fig.text(0.02, 0.02, "Correlaciones de Pearson entre el target (realized alpha del mes t+1) y los predictores del "
             "mes t (estandarizados mes a mes, antes de imputar missing). ETFs elegibles.", fontsize=8.5, color=ink2)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(destino, dpi=200, facecolor=fondo)
    plt.close(fig)


def exportar_revision_tutor(bruto, reg, est, eleg, dias, meses, lista_meses, destino, r, fac):
    """Excel para que el tutor revise la coherencia de los datos:
       - Percentiles (P5, P25, P50, P75, P95), media, desviación, mínimo y máximo de cada variable, calculados con
         fórmulas de Excel sobre las hojas 'Panel', 'Mercado_mensual' y 'Rentabilidades_diarias'.
       - Panel: valores sin estandarizar de cada ETF-mes elegible (incluye alpha y betas de su regresión).
       - Mercado_mensual: Rm y RF de cada mes de la muestra (diarios de Ken French compuestos) y media de los ETFs.
       - Rentabilidades_diarias: Rm, RF y rentabilidad diaria de cada ETF en los meses en que es elegible.
       - Betas rolling: todas las regresiones FF5+MOM válidas (ventana, días, alpha, betas, t-stats, R²)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    F = "Arial"
    f_norm, f_bold = Font(name=F, size=10), Font(name=F, size=10, bold=True)
    f_head = Font(name=F, size=10, bold=True, color="FFFFFF")
    f_title = Font(name=F, size=13, bold=True)
    fill_head = PatternFill("solid", fgColor="1F3864")
    fill_band = PatternFill("solid", fgColor="EAF2F8")
    borde = Border(bottom=Side(style="thin", color="BFBFBF"))
    centro = Alignment(horizontal="center", vertical="center", wrap_text=True)
    PCT, PCT_BP, NUM2, NUM3, NUM0, NUM1 = "0.00%", "0.000%", "#,##0.00", "0.000", "#,##0", "#,##0.0"

    nombres = est["nombre"]
    # ---------------- Panel (ETF-mes elegibles, valores brutos) ----------------
    p = bruto.copy()
    p["nombre"] = nombres.reindex(p["isin"]).values
    per = pd.PeriodIndex(p["mes"], freq="M")
    beta_cols = [("b_alpha", "alpha diario (intercepto)"), ("b_mkt_rf", "beta MKT"), ("b_smb", "beta SMB"),
                 ("b_hml", "beta HML"), ("b_rmw", "beta RMW"), ("b_cma", "beta CMA"), ("b_mom", "beta MOM")]
    for c, _ in beta_cols:
        st = reg[c].stack(future_stack=True)
        p[c] = st.reindex(list(zip(per, p["isin"]))).values
    p["tna"] = p["tna"] / 1e6
    p["value_added"] = p["value_added"] / 1e6
    columnas = [  # (columna, cabecera, formato, unidad para la tabla de percentiles)
        ("mes", "Mes (t)", None, None), ("isin", "ISIN", None, None), ("nombre", "Nombre", None, None),
        ("target", "Target: realized alpha t+1", PCT, "% mensual"),
        ("realized_alpha", "Realized alpha (t)", PCT, "% mensual"),
        ("ret_mensual", "Rentabilidad mensual del ETF (t)", PCT, "% mensual"),
        ("alpha_tstat", "Alpha t-stat", NUM2, "t-stat"),
        ("tna", "TNA (M USD)", NUM1, "millones USD"),
        ("expense_ratio", "Expense ratio (%)", NUM2, "% anual"),
        ("age", "Age (meses)", NUM1, "meses"),
        ("flows", "Flows (winsorizados)", PCT, "% mensual"),
        ("manager_tenure", "Manager tenure (años)", NUM2, "años"),
        ("turnover", "Turnover (%)", NUM1, "% anual"),
        ("vol_flows", "Volatilidad de flows", PCT, "desv. mensual"),
        ("value_added", "Value added (M USD)", NUM2, "millones USD"),
        ("mkt_beta_tstat", "Market beta t-stat", NUM2, "t-stat"),
        ("rmw_beta_tstat", "Profitability beta t-stat", NUM2, "t-stat"),
        ("cma_beta_tstat", "Investment beta t-stat", NUM2, "t-stat"),
        ("smb_beta_tstat", "Size beta t-stat", NUM2, "t-stat"),
        ("hml_beta_tstat", "Value beta t-stat", NUM2, "t-stat"),
        ("mom_beta_tstat", "Momentum beta t-stat", NUM2, "t-stat"),
        ("r2", "R²", NUM3, "proporción"),
        ("spread_medio", "Spread medio (%)", NUM3, "% del precio"),
        ("prem_disc_abs_medio", "|Premium/discount| medio (%)", NUM3, "%"),
        ("prem_disc_vol", "Volatilidad premium/discount (%)", NUM3, "%"),
        ("semitransparente", "Semitransparente (0/1)", NUM0, "dummy"),
        ("convertido", "Convertido (0/1)", NUM0, "dummy"),
    ] + [(c, h, NUM3 if c != "b_alpha" else PCT_BP, "beta" if c != "b_alpha" else "% diario") for c, h in beta_cols]

    wb = Workbook()
    # ---------------- Léeme ----------------
    ws0 = wb.active
    ws0.title = "Léeme"
    texto = [
        ("Revisión de coherencia de los datos – TFG ETFs activos", f_title),
        ("", f_norm),
        ("Hojas", f_bold),
        ("Percentiles: P5, P25, P50, P75 y P95 (y media, desviación, mínimo, máximo, nº de observaciones) de cada "
         "variable. Se calculan con fórmulas de Excel sobre la hoja Panel, así que se pueden comprobar.", f_norm),
        ("Panel: una fila por ETF y mes elegible, con los valores SIN estandarizar del mes t (características), el "
         "target (realized alpha de t+1), la rentabilidad del mes t y el alpha y las betas de la regresión de t.",
         f_norm),
        ("Mercado_mensual: rentabilidad del mercado (Rm) y del activo libre de riesgo (RF) de cada mes de la muestra, "
         "con el número de ETFs elegibles y su rentabilidad media (equiponderada) para comparar mes a mes.", f_norm),
        ("Rentabilidades_diarias: una fila por día hábil de la muestra con Rm, RF y la rentabilidad diaria de cada "
         "ETF (una columna por ISIN) en los meses en que es elegible; vacía en los demás.", f_norm),
        ("Betas_rolling: todas las regresiones FF5+MOM válidas de los ETFs del universo (también meses en que el "
         "ETF no es elegible): ventana usada, días válidos, alpha, betas, t-stats y R².", f_norm),
        ("", f_norm),
        ("Definiciones", f_bold),
        ("Regresión: rentabilidad diaria del ETF (DRI) en exceso del risk-free sobre MKT-RF, SMB, HML, RMW, CMA y "
         "MOM (Ken French), con los 12 meses de datos diarios que terminan en el mes t; mínimo 210 días válidos.", f_norm),
        ("Realized alpha del mes m: suma de los alphas diarios del mes m calculados con las betas de la ventana que "
         "termina en m-1. Target del mes t = realized alpha de t+1.", f_norm),
        ("Universo elegible en t: vivo al cierre, edad ≥ 12 meses, TNA ≥ 5 M USD alcanzado, Equity % > 70 y "
         "regresión válida. Muestra: enero 2021 – agosto 2026.", f_norm),
        ("Expense ratio y turnover: la memoria anual más reciente que ya era pública (la del año A se usa desde abril "
         "de A+1; si falta, la anterior). Flows winsorizados "
         "P1–P99 cada mes. Alphas en % mensual; alpha de la regresión en % diario.", f_norm),
        ("Rentabilidades de los ETFs: variación del DRI (Daily Return Index de Morningstar: rentabilidad total con "
         "dividendos reinvertidos, neta de gastos). La mensual va del último dato de t-1 al último de t; la diaria, "
         "entre dos días hábiles consecutivos con dato. Son las mismas rentabilidades que entran en las regresiones.",
         f_norm),
        ("Rentabilidad del mercado (Rm) = MKT-RF + RF de Ken French (rentabilidad total de la cartera de mercado "
         "ponderada por capitalización). La mensual compone las diarias del mes: (1+R1)·(1+R2)·…·(1+Rn) − 1.", f_norm),
        ("En la hoja Percentiles, las filas de los ETFs juntan todos los ETF-mes (o ETF-día) elegibles; las del "
         "mercado tienen una observación por mes (o por día) de la muestra.", f_norm),
    ]
    for i, (t, f) in enumerate(texto, start=1):
        c = ws0.cell(row=i, column=1, value=t)
        c.font = f
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws0.column_dimensions["A"].width = 120

    def cabecera(ws, cabeceras, fila=1):
        for j, h in enumerate(cabeceras, start=1):
            c = ws.cell(row=fila, column=j, value=h)
            c.font, c.fill, c.alignment = f_head, fill_head, centro
        ws.row_dimensions[fila].height = 42
        ws.freeze_panes = ws.cell(row=fila + 1, column=4 if ws.title != "Percentiles" else 2)

    # ---------------- Panel ----------------
    wsP = wb.create_sheet("Panel")
    cabecera(wsP, [h for _, h, _, _ in columnas])
    vals = p[[c for c, _, _, _ in columnas]]
    for i, fila in enumerate(vals.itertuples(index=False), start=2):
        for j, v in enumerate(fila, start=1):
            if isinstance(v, float) and np.isnan(v):
                continue
            c = wsP.cell(row=i, column=j, value=v.item() if hasattr(v, "item") else v)
            c.font = f_norm
            fmt = columnas[j - 1][2]
            if fmt:
                c.number_format = fmt
    n_filas = len(vals) + 1
    wsP.auto_filter.ref = f"A1:{get_column_letter(len(columnas))}{n_filas}"
    for j, (col, h, _, _) in enumerate(columnas, start=1):
        wsP.column_dimensions[get_column_letter(j)].width = 34 if col == "nombre" else (15 if col == "isin" else 13)

    # ---------------- Rentabilidades del mercado y diarias de los ETFs ----------------
    per_panel = pd.PeriodIndex(sorted(p["mes"].unique()), freq="M")
    en_muestra = np.asarray(meses.isin(per_panel))                 # días hábiles de los meses del panel
    meses_d = meses[en_muestra]
    rm_d = (fac["mkt_rf"] + fac["rf"])[en_muestra]
    rf_d = fac["rf"][en_muestra]
    rm_m = (1 + rm_d).groupby(meses_d).prod() - 1
    rf_m = (1 + rf_d).groupby(meses_d).prod() - 1
    ew = p.groupby("mes")["ret_mensual"].agg(["count", "mean"])

    wsM = wb.create_sheet("Mercado_mensual")
    cabM = ["Mes", "Rm (mercado)", "RF", "Rm − RF", "Nº ETFs elegibles", "Media de los ETFs elegibles (EW)"]
    cabecera(wsM, cabM)
    for i, t in enumerate(per_panel, start=2):
        fila = [str(t), float(rm_m[t]), float(rf_m[t]), float(rm_m[t] - rf_m[t]),
                int(ew.loc[str(t), "count"]), float(ew.loc[str(t), "mean"])]
        for j, (v, fm) in enumerate(zip(fila, [None, PCT, PCT_BP, PCT, NUM0, PCT]), start=1):
            c = wsM.cell(row=i, column=j, value=v)
            c.font = f_norm
            if fm:
                c.number_format = fm
    n_mm = len(per_panel) + 1
    wsM.freeze_panes = "B2"
    for j in range(1, len(cabM) + 1):
        wsM.column_dimensions[get_column_letter(j)].width = 16

    etfs = sorted(p["isin"].unique())                              # ETFs elegibles algún mes
    mask = eleg.reindex(index=meses_d, columns=etfs).fillna(False).to_numpy(bool)
    rd = r.loc[en_muestra, etfs].where(mask)
    wsD = wb.create_sheet("Rentabilidades_diarias")
    cabecera(wsD, ["Fecha", "Rm (mercado)", "RF"] + etfs)
    for i, (d, fila) in enumerate(zip(rd.index, rd.to_numpy()), start=2):
        c = wsD.cell(row=i, column=1, value=d.to_pydatetime())
        c.font, c.number_format = f_norm, "dd/mm/yyyy"
        for j, v in ((2, rm_d.loc[d]), (3, rf_d.loc[d])):
            c = wsD.cell(row=i, column=j, value=float(v))
            c.font, c.number_format = f_norm, PCT_BP
        for j in np.flatnonzero(~np.isnan(fila)):
            c = wsD.cell(row=i, column=j + 4, value=float(fila[j]))
            c.font, c.number_format = f_norm, PCT_BP
    n_d = len(rd) + 1
    ult_d = get_column_letter(len(etfs) + 3)
    wsD.column_dimensions["A"].width = 12
    for j in range(2, len(etfs) + 4):
        wsD.column_dimensions[get_column_letter(j)].width = 14

    # ---------------- Percentiles (fórmulas sobre Panel y las hojas de rentabilidades) ----------------
    wsS = wb.create_sheet("Percentiles", 1)
    cab = ["Variable", "Unidad", "Nº obs.", "Media", "Desv. típica", "Mínimo", "P5", "P25", "P50 (mediana)",
           "P75", "P95", "Máximo"]
    cabecera(wsS, cab)
    filas_stats = []   # (variable, unidad, rango, formato)
    for j, (col, h, fmt, unidad) in enumerate(columnas, start=1):
        if unidad:
            L = get_column_letter(j)
            filas_stats.append((h, unidad, f"Panel!${L}$2:${L}${n_filas}", fmt))
        if col == "ret_mensual":   # las otras tres rentabilidades, justo debajo de la del ETF
            filas_stats += [
                ("Rentabilidad mensual del mercado (Rm)", "% mensual", f"Mercado_mensual!$B$2:$B${n_mm}", PCT),
                ("Rentabilidad diaria del ETF", "% diario", f"Rentabilidades_diarias!$D$2:${ult_d}${n_d}", PCT_BP),
                ("Rentabilidad diaria del mercado (Rm)", "% diario", f"Rentabilidades_diarias!$B$2:$B${n_d}", PCT_BP),
            ]
    for i, (h, unidad, rng, fmt) in enumerate(filas_stats, start=2):
        formulas = [f"=COUNT({rng})", f"=AVERAGE({rng})", f"=STDEV({rng})", f"=MIN({rng})"] + \
                   [f"=PERCENTILE({rng},{q})" for q in (0.05, 0.25, 0.5, 0.75, 0.95)] + [f"=MAX({rng})"]
        wsS.cell(row=i, column=1, value=h).font = f_bold
        wsS.cell(row=i, column=2, value=unidad).font = f_norm
        for k, fm in enumerate(formulas, start=3):
            c = wsS.cell(row=i, column=k, value=fm)
            c.font = f_norm
            c.number_format = NUM0 if k == 3 else ("0.00" if unidad == "dummy" else fmt)
        if i % 2 == 0:
            for k in range(1, len(cab) + 1):
                wsS.cell(row=i, column=k).fill = fill_band
        for k in range(1, len(cab) + 1):
            wsS.cell(row=i, column=k).border = borde
    ult = wsS.max_row
    nota = wsS.cell(row=ult + 2, column=1, value=(
        "Fuente: hoja Panel (ETF-mes elegibles, enero 2021 – agosto 2026, valores sin estandarizar); rentabilidades "
        "del mercado y diarias: hojas Mercado_mensual y Rentabilidades_diarias. Percentiles con PERCENTILE de Excel "
        "(interpolación lineal). Las celdas vacías (missing) no cuentan."))
    nota.font = Font(name=F, size=9, italic=True)
    wsS.column_dimensions["A"].width = 38
    wsS.column_dimensions["B"].width = 14
    for k in range(3, len(cab) + 1):
        wsS.column_dimensions[get_column_letter(k)].width = 13

    # ---------------- Betas rolling ----------------
    wsB = wb.create_sheet("Betas_rolling")
    inicio, fin = {}, {}
    for t in lista_meses[VENTANA_MESES - 1:]:
        sel = (meses >= t - (VENTANA_MESES - 1)) & (meses <= t)
        inicio[t], fin[t] = dias[sel].min(), dias[sel].max()
    coefs = ["alpha"] + FACTORES
    filas = []
    for t in lista_meses[VENTANA_MESES - 1:]:
        validos = reg["r2"].loc[t].dropna().index
        for i in validos:
            filas.append([str(t), i, nombres.get(i, ""), inicio[t].to_pydatetime(), fin[t].to_pydatetime(),
                          int(reg["n_dias"].loc[t, i])] +
                         [float(reg[f"b_{c}"].loc[t, i]) for c in coefs] +
                         [float(reg[f"t_{c}"].loc[t, i]) for c in coefs] +
                         [float(reg["r2"].loc[t, i]), "Sí" if bool(eleg.loc[t, i]) else "No"])
    cabB = (["Mes (fin de ventana)", "ISIN", "Nombre", "Inicio ventana", "Fin ventana", "Días válidos",
             "Alpha diario", "Beta MKT", "Beta SMB", "Beta HML", "Beta RMW", "Beta CMA", "Beta MOM",
             "t-stat alpha", "t-stat MKT", "t-stat SMB", "t-stat HML", "t-stat RMW", "t-stat CMA", "t-stat MOM",
             "R²", "Elegible en ese mes"])
    cabecera(wsB, cabB)
    fmtB = [None, None, None, "dd/mm/yyyy", "dd/mm/yyyy", NUM0, PCT_BP] + [NUM3] * 6 + [NUM2] * 7 + [NUM3, None]
    for r, fila in enumerate(filas, start=2):
        for j, v in enumerate(fila, start=1):
            c = wsB.cell(row=r, column=j, value=v)
            c.font = f_norm
            if fmtB[j - 1]:
                c.number_format = fmtB[j - 1]
    wsB.auto_filter.ref = f"A1:{get_column_letter(len(cabB))}{len(filas) + 1}"
    for j in range(1, len(cabB) + 1):
        wsB.column_dimensions[get_column_letter(j)].width = 34 if j == 3 else (15 if j in (2, 4, 5) else 11)
    wb.calculation.fullCalcOnLoad = True   # Excel calcula las fórmulas de percentiles al abrir el fichero
    wb.save(destino)
    return len(p), len(filas)


PAPER_NOMBRES = {"target": "realized alpha", "realized_alpha": "realized alpha lagged",
                 "alpha_tstat": "alpha (intercept t-stat)", "tna": "total net assets", "expense_ratio": "expense ratio",
                 "age": "age", "flows": "flows", "manager_tenure": "manager tenure", "turnover": "turnover ratio",
                 "vol_flows": "vol. of flows", "value_added": "value added", "mkt_beta_tstat": "market beta t-stat",
                 "rmw_beta_tstat": "profit. beta t-stat", "cma_beta_tstat": "invest. beta t-stat",
                 "smb_beta_tstat": "size beta t-stat", "hml_beta_tstat": "value beta t-stat",
                 "mom_beta_tstat": "momentum beta t-stat", "r2": "R2"}


def dataset_trimestral(reg, rex, F, meses, lista_meses, eleg, flows, value_added, vol_flows, tna_m, er_m, to_m,
                       age, tenure):
    """Robustez del diseño (sección 13): horizonte TRIMESTRAL. Al cierre de cada trimestre q (marzo, junio,
    septiembre y diciembre) se calculan las 17 características y el target es el alpha del trimestre siguiente.
      - Target: alphas diarios de q+1 con las betas de la regresión de 12 meses que termina al cierre de q (fijas
        durante todo q+1), sumados. Mínimo 10/12 de los días hábiles del trimestre.
      - Realized alpha (característica): lo mismo para el propio trimestre q, con las betas del cierre de q-1.
      - Flows y value added: suma de sus valores mensuales del trimestre (mínimo 2 de 3); los flows se
        winsorizan P1-P99 cada trimestre.
      - Resto (TNA, expense ratio, turnover, age, tenure, volatilidad de flows de 12 meses, t-stats y R² de la
        regresión de 12 meses): su valor al cierre del trimestre.
      - Elegibles: los del mes de cierre del trimestre. Estandarización por trimestre y faltantes a 0."""
    ultimo = lista_meses.max()
    cierres = [m for m in lista_meses if m.month % 3 == 0 and m >= pd.Period(PRIMER_MES, "M")]
    cols = eleg.columns

    def alpha_trimestre(fin, mes_betas):
        if fin > ultimo or mes_betas not in reg["b_mkt_rf"].index:
            return pd.Series(np.nan, index=cols)
        sel = np.asarray((meses >= fin - 2) & (meses <= fin))
        B = np.column_stack([reg[f"b_{f}"].loc[mes_betas].values for f in FACTORES])
        a_d = rex.values[sel] - F[sel] @ B.T
        valid = ~np.isnan(a_d)
        suma = np.where(valid, a_d, 0.0).sum(0)
        ok = (valid.sum(0) >= MIN_FRAC_DIAS_MES * sel.sum()) & ~np.isnan(B).any(1)
        return pd.Series(np.where(ok, suma, np.nan), index=cols)

    ra_q = pd.DataFrame({q: alpha_trimestre(q, q - 3) for q in cierres}).T
    target_q = pd.DataFrame({q: alpha_trimestre(q + 3, q) for q in cierres}).T
    flows_q = winsor_cs(flows.rolling(3, min_periods=2).sum().reindex(cierres))
    va_q = value_added.rolling(3, min_periods=2).sum().reindex(cierres)
    car = {"realized_alpha": ra_q, "flows": flows_q, "value_added": va_q, "vol_flows": vol_flows, "tna": tna_m,
           "expense_ratio": er_m, "age": age, "manager_tenure": tenure, "turnover": to_m,
           "alpha_tstat": reg["t_alpha"], "mkt_beta_tstat": reg["t_mkt_rf"], "rmw_beta_tstat": reg["t_rmw"],
           "cma_beta_tstat": reg["t_cma"], "smb_beta_tstat": reg["t_smb"], "hml_beta_tstat": reg["t_hml"],
           "mom_beta_tstat": reg["t_mom"], "r2": reg["r2"], "target": target_q}
    e = eleg.reindex(cierres).stack()
    idx = e[e].index
    b = pd.DataFrame(index=idx)
    for c, w in car.items():
        b[c] = w.reindex(cierres).stack(future_stack=True).reindex(idx).values
    b.index.names = ["mes", "isin"]
    b = b.reset_index()
    b["mes"] = b["mes"].astype(str)
    est_q = b.copy()
    for c in BASE:
        g = est_q.groupby("mes")[c]
        est_q[c] = ((est_q[c] - g.transform("mean")) / g.transform("std")).fillna(0.0)
    out = est_q.rename(columns=PAPER_NOMBRES).rename(columns={"isin": "fundno", "mes": "mes_caracteristicas"})
    out["Date"] = (pd.PeriodIndex(out["mes_caracteristicas"], freq="M") + 3).strftime("%Y%m")   # fin del trimestre
    out[["Date", "fundno", "mes_caracteristicas"] + list(PAPER_NOMBRES.values())].to_csv(
        OUT / "dataset_ml_trimestral.csv.gz", index=False, float_format="%.6g", compression="gzip")
    b.to_csv(OUT / "caracteristicas_brutas_trimestral.csv.gz", index=False, float_format="%.6g", compression="gzip")
    log(f"- dataset_ml_trimestral.csv.gz (robustez trimestral): {len(b):,} ETF-trimestre en {len(cierres)} "
        f"trimestres ({cierres[0]} a {cierres[-1]}), {int(b['target'].notna().sum()):,} con target")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("# Informe de construcción del target y los predictores\n")

    # ------------------------------------------------------------------ 1. Factores y calendario
    ff5 = leer_ff(FF5_FILE, ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"])
    mom = leer_ff(MOM_FILE, ["mom"])
    fac = ff5.join(mom, how="inner")
    est = pd.read_csv(DATOS / "etf_estaticos.csv",
                      parse_dates=["fecha_inception", "fecha_baja", "fecha_cotizacion", "primer_dato_dri"])
    est = est.set_index("isin")
    univ = est.index[est["universo_principal"] == 1]
    if EXCLUIR_SECTORIALES:
        n0 = len(univ)
        univ = univ[est.loc[univ, "grupo_categoria_us"] != "Sector Equity"]
        log(f"- ROBUSTEZ: universo sin Sector Equity ({n0 - len(univ)} ETFs fuera; quedan {len(univ)})")
    p = pd.read_csv(DATOS / "panel_diario.csv.gz", parse_dates=["fecha"])
    p = p[p["isin"].isin(univ)]
    fac = fac[(fac.index >= p["fecha"].min()) & (fac.index <= p["fecha"].max())]
    dias = fac.index
    log("## 1. Factores y calendario")
    log(f"- Factores FF5 + Momentum diarios de Ken French (en %, pasados a decimal): {dias.min().date()} a "
        f"{dias.max().date()} ({len(dias)} días). Los datos de los ETFs posteriores a la última fecha de "
        "factores no se usan.")
    fuera = sorted(set(p["fecha"]) - set(dias))
    log(f"- Días del panel sin factores (posteriores a {dias.max().date()}): {len(fuera)}")

    def ancho(col):
        return p.pivot(index="fecha", columns="isin", values=col).reindex(index=dias, columns=univ)

    dri, tna = ancho("dri"), ancho("tna")
    spread, pdisc = ancho("spread"), ancho("prem_disc")

    # Rentabilidades diarias: solo entre días hábiles consecutivos con dato (sin rellenar huecos)
    r = dri / dri.shift(1) - 1
    rex = r.sub(fac["rf"], axis=0)
    F = fac[FACTORES].values
    X = np.column_stack([np.ones(len(dias)), F])          # T x 7
    k = X.shape[1]
    meses = dias.to_period("M")
    lista_meses = pd.period_range(meses.min(), meses.max(), freq="M")
    log(f"- Rentabilidades diarias en exceso (DRI): {int(rex.notna().sum().sum()):,} observaciones válidas")

    # ------------------------------------------------------------------ 2. Regresiones rolling
    log("\n## 2. Regresión FF5+MOM rolling (12 meses diarios, mínimo 210 días)")
    nombres_coef = ["alpha"] + FACTORES
    reg = {c: pd.DataFrame(np.nan, index=lista_meses, columns=univ) for c in
           [f"b_{x}" for x in nombres_coef] + [f"t_{x}" for x in nombres_coef] + ["r2", "n_dias"]}
    Y_all = rex.values                                    # T x N
    n_singulares = [0]
    for t in lista_meses[VENTANA_MESES - 1:]:
        sel = (meses >= t - (VENTANA_MESES - 1)) & (meses <= t)
        Xw, Yw = X[sel], Y_all[sel]
        M = ~np.isnan(Yw)
        n = M.sum(0)
        ok = n >= MIN_DIAS_REG
        reg["n_dias"].loc[t] = n
        if not ok.any():
            continue
        Xw_, Yw_, M_ = Xw, np.where(M, Yw, 0.0)[:, ok], M[:, ok].astype(float)
        XtX = np.einsum("tk,tn,tl->nkl", Xw_, M_, Xw_)
        Xty = np.einsum("tk,tn->nk", Xw_, Yw_)
        # Matrices singulares (p. ej. un ETF con rentabilidades constantes): esa regresión se marca como no válida
        # en lugar de detener el script
        rango = np.linalg.matrix_rank(XtX)
        regular = rango == k
        n_singulares[0] += int((~regular).sum())
        inv = np.full_like(XtX, np.nan)
        if regular.any():
            inv[regular] = np.linalg.inv(XtX[regular])
        b = np.einsum("nkl,nl->nk", inv, Xty)             # N x k (NaN si la matriz era singular)
        res = (Yw_ - Xw_ @ b.T) * M_
        sse = (res ** 2).sum(0)
        nn = M_.sum(0)
        s2 = sse / (nn - k)
        se = np.sqrt(np.einsum("nkk->nk", inv) * s2[:, None])
        ybar = Yw_.sum(0) / nn
        sst = (((Yw_ - ybar) * M_) ** 2).sum(0)
        cols = univ[ok]
        for j, c in enumerate(nombres_coef):
            reg[f"b_{c}"].loc[t, cols] = b[:, j]
            reg[f"t_{c}"].loc[t, cols] = b[:, j] / se[:, j]
        reg["r2"].loc[t, cols] = 1 - sse / sst
    n_reg = int(reg["r2"].notna().sum().sum())
    control["Regresiones válidas (ETF-mes)"] = n_reg
    control["Regresiones descartadas por matriz singular"] = n_singulares[0]
    log(f"- Regresiones válidas (ETF × mes con ≥ {MIN_DIAS_REG} días): {n_reg:,}")

    # ------------------------------------------------------------------ 3. Realized alpha mensual
    log(f"\n## 3. Realized alpha mensual (betas de la ventana que termina en m-1, agregación: {AGREGACION_ALPHA})")
    ra = pd.DataFrame(np.nan, index=lista_meses, columns=univ)
    ra_alt = pd.DataFrame(np.nan, index=lista_meses, columns=univ)   # la otra agregación, solo para comparar
    dias_mes = pd.Series(meses).value_counts()
    for m in lista_meses[VENTANA_MESES:]:
        sel = meses == m
        B = np.column_stack([reg[f"b_{f}"].loc[m - 1].values for f in FACTORES])   # N x 6
        a_d = rex.values[sel] - F[sel] @ B.T                                         # días x N
        valid = ~np.isnan(a_d)
        nval = valid.sum(0)
        suma = np.where(valid, a_d, 0.0).sum(0)
        geom = np.expm1(np.where(valid, np.log1p(np.where(valid, a_d, 0.0)), 0.0).sum(0))
        val = suma if AGREGACION_ALPHA == "suma" else geom
        ra_alt.loc[m] = np.where((nval >= MIN_FRAC_DIAS_MES * dias_mes[m]) & ~np.isnan(B).any(1),
                                 geom if AGREGACION_ALPHA == "suma" else suma, np.nan)
        minimo = MIN_FRAC_DIAS_MES * dias_mes[m]
        ra.loc[m] = np.where((nval >= minimo) & ~np.isnan(B).any(1), val, np.nan)
    control["Realized alpha mensuales válidos (ETF-mes)"] = int(ra.notna().sum().sum())
    ok = ra.notna() & ra_alt.notna()
    log(f"- Agregación de los alphas diarios: {AGREGACION_ALPHA} (código del paper: suma). Comparación con la "
        f"alternativa: correlación {np.corrcoef(ra.where(ok).stack().dropna(), ra_alt.where(ok).stack().dropna())[0, 1]:.4f}, diferencia media "
        f"absoluta {(ra - ra_alt).abs().stack().mean() * 1e4:.2f} pb")
    log(f"- ETF-mes con realized alpha (≥ {MIN_FRAC_DIAS_MES:.0%} de días válidos en el mes): "
        f"{int(ra.notna().sum().sum()):,}")

    # ------------------------------------------------------------------ 4. Variables mensuales
    log("\n## 4. Características mensuales")
    def fin_de_mes(w):   # último dato disponible dentro de cada mes
        return w.groupby(meses).last().reindex(lista_meses)
    dri_m, tna_m = fin_de_mes(dri), fin_de_mes(tna)
    ret_m = dri_m / dri_m.shift(1) - 1
    flows = (tna_m - tna_m.shift(1) * (1 + ret_m)) / tna_m.shift(1)
    # Como el paper (filtro de 5 M USD): no se usan observaciones ANTERIORES a la primera con TNA >= 5 M; esa
    # primera observación sí entra. Los flows extremos que queden los controla la winsorización P1-P99.
    tna_alcanzado = (tna.groupby(meses).max().reindex(lista_meses) >= TNA_MIN).cummax()
    flows = flows.where(tna_alcanzado.fillna(False).astype(bool))   # el mes en que alcanza 5 M ya entra
    flows_w = winsor_cs(flows)
    vol_flows = flows_w.rolling(12, min_periods=MIN_MESES_VOLFLOWS).std()
    log(f"- Flows (fórmula del paper, winsorizados P1–P99 cada mes): {int(flows.notna().sum().sum()):,} ETF-mes; "
        f"volatilidad de flows (12 meses, mín. {MIN_MESES_VOLFLOWS}): {int(vol_flows.notna().sum().sum()):,}")

    # Expense ratio y turnover: en cada mes, la memoria anual más reciente que ya era pública. La del año A se usa
    # desde el mes MES_DISPONIBLE_ANUAL de A+1 (abril); antes, la del año A-1. Si falta, la anterior.
    pa = pd.read_csv(DATOS / "panel_anual.csv")
    er_a = pa.pivot(index="anio", columns="isin", values="expense_ratio").reindex(columns=univ)
    to_a = pa.pivot(index="anio", columns="isin", values="turnover").reindex(columns=univ)
    # ETFs convertidos: solo datos anuales PUROS de su etapa como ETF. Se descartan el año de la conversión y
    # los anteriores (la memoria anual del año de conversión mezcla meses como mutual fund). Ejemplo: conversión
    # en junio de 2023 -> primer dato anual válido 2024, que se usa a partir de abril de 2025.
    anio_conv = est.loc[univ, "fecha_cotizacion"].dt.year.where(est.loc[univ, "convertido"] == 1)
    anios_dato = np.asarray(er_a.index)
    pre_conv = pd.DataFrame(anios_dato[:, None] <= anio_conv.values[None, :], index=er_a.index, columns=univ)
    control["Expense ratios anuales preconversión descartados"] = int((er_a.notna() & pre_conv).sum().sum())
    control["Turnovers anuales preconversión descartados"] = int((to_a.reindex(er_a.index).notna() & pre_conv).sum().sum())
    er_a = er_a.mask(pre_conv)
    to_a = to_a.reindex(er_a.index).mask(pre_conv)
    if CERO_ES_MISSING:
        n_er0, n_to0 = int((er_a == 0).sum().sum()), int((to_a == 0).sum().sum())
        control["Expense ratios anuales = 0 pasados a faltante"] = n_er0
        control["Turnovers anuales = 0 pasados a faltante"] = n_to0
        er_a = er_a.mask(er_a == 0)
        to_a = to_a.mask(to_a == 0)
        log(f"- Expense ratio y turnover anuales iguales a 0 pasados a dato faltante (tutoría): {n_er0} y {n_to0} "
            "datos anuales; si hay una memoria anterior, se usa esa")
    def ultimo_anual_publico(m):   # año de la memoria anual más reciente que ya era pública en el mes m
        return m.year - 1 if m.month >= MES_DISPONIBLE_ANUAL else m.year - 2
    anio_pub = pd.Series([ultimo_anual_publico(m) for m in lista_meses], index=lista_meses)
    er_y, to_y, er_fuente, er_anio, to_anio = {}, {}, {}, {}, {}
    nacimiento = est.loc[univ, "fecha_inception"].where(est.loc[univ, "convertido"] == 0,
                                                        est.loc[univ, "fecha_cotizacion"])
    for A in sorted(set(anio_pub)):
        e1 = er_a.loc[A] if A in er_a.index else pd.Series(np.nan, index=univ)
        e2 = er_a.loc[A - 1] if (A - 1) in er_a.index else pd.Series(np.nan, index=univ)
        prev = er_a.loc[er_a.index <= A].notna().any() if (er_a.index <= A).any() else pd.Series(False, index=univ)
        joven = nacimiento >= pd.Timestamp(f"{A}-01-01")
        folleto = est.loc[univ, "er_folleto_actual"].where(joven & ~prev)
        if not USAR_ER_FOLLETO:
            folleto = folleto * np.nan
        er_y[A] = e1.fillna(e2).fillna(folleto)
        er_fuente[A] = pd.Series(np.select([e1.notna(), e2.notna(), folleto.notna()],
                                           ["última memoria anual publicada", "penúltima memoria anual publicada",
                                            "folleto (primer año de vida)"], "missing"), index=univ)
        er_anio[A] = pd.Series(np.select([e1.notna(), e2.notna()], [A, A - 1], np.nan), index=univ)
        t1 = to_a.loc[A] if A in to_a.index else pd.Series(np.nan, index=univ)
        t2 = to_a.loc[A - 1] if (A - 1) in to_a.index else pd.Series(np.nan, index=univ)
        to_y[A] = t1.fillna(t2)
        to_anio[A] = pd.Series(np.select([t1.notna(), t2.notna()], [A, A - 1], np.nan), index=univ)
    er_m = pd.DataFrame([er_y[anio_pub[m]] for m in lista_meses], index=lista_meses)
    to_m = pd.DataFrame([to_y[anio_pub[m]] for m in lista_meses], index=lista_meses)
    er_fuente_m = pd.DataFrame([er_fuente[anio_pub[m]] for m in lista_meses], index=lista_meses)
    er_anio_m = pd.DataFrame([er_anio[anio_pub[m]] for m in lista_meses], index=lista_meses)
    to_anio_m = pd.DataFrame([to_anio[anio_pub[m]] for m in lista_meses], index=lista_meses)
    # Control anti look-ahead: ningún mes usa una memoria anual que aún no era pública (supuesto: Morningstar fecha
    # cada dato anual con el año en que cierra el ejercicio)
    assert not er_anio_m.gt(anio_pub, axis=0).any().any(), "Expense ratio de una memoria aún no publicada"
    assert not to_anio_m.gt(anio_pub, axis=0).any().any(), "Turnover de una memoria aún no publicada"
    meses_txt = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
                 "noviembre", "diciembre"]
    log(f"- Expense ratio y turnover: la memoria anual del año A se usa desde {meses_txt[MES_DISPONIBLE_ANUAL - 1]} "
        "de A+1, cuando ya es pública (Rule 30e-1: envío a los partícipes en 60 días; Form N-CSR: registro en la "
        "SEC en 10 días más). Comprobado que ningún mes usa una memoria posterior. Supuesto: Morningstar fecha cada "
        "dato anual con el año en que cierra el ejercicio")

    # Value added (Berk y van Binsbergen): (alpha + ER/12) x TNA_{t-1}, ER en decimal
    value_added = (ra + er_m / 100 / 12) * tna_m.shift(1)

    # Age (meses) desde inception o, en los convertidos, desde la cotización como ETF
    fin_mes = pd.DatetimeIndex([m.to_timestamp(how="end").normalize() for m in lista_meses])
    age = pd.DataFrame({i: (fin_mes - nacimiento[i]).days / 30.4375 for i in univ}, index=lista_meses)

    # Manager tenure medio de los gestores activos a fin de mes
    tenure = pd.DataFrame({i: [tenure_media(est.loc[i, "historial_gestores"], f) for f in fin_mes] for i in univ},
                          index=lista_meses)
    log(f"- Manager tenure reconstruido desde Manager History: {int(tenure.notna().sum().sum()):,} ETF-mes")

    # Bloque ETF (medias del mes)
    spread_m = spread.groupby(meses).mean().reindex(lista_meses)
    pd_abs_m = pdisc.abs().groupby(meses).mean().reindex(lista_meses)
    pd_vol_m = pdisc.groupby(meses).std().reindex(lista_meses)
    if WINSORIZAR_ETF:
        # Igual que los flows: cada mes, entre los ETFs que ya han alcanzado 5 M de patrimonio
        alc = tna_alcanzado.fillna(False).astype(bool)
        spread_m, pd_abs_m, pd_vol_m = (winsor_cs(v.where(alc)) for v in (spread_m, pd_abs_m, pd_vol_m))
        log("- Bloque ETF: spread, |premium/discount| y volatilidad del premium/discount winsorizados cada mes al "
            f"{WINSOR[0]:.0%} y al {WINSOR[1]:.0%} (como los flows)")
    else:
        log("- Bloque ETF SIN winsorizar (prueba de robustez)")

    # Equity % (último dato disponible) y TNA >= 5 M alcanzado alguna vez
    pm = pd.read_csv(DATOS / "panel_mensual.csv.gz")
    pm["mes"] = pd.PeriodIndex(pm["mes"], freq="M")
    eq = pm.pivot(index="mes", columns="isin", values="equity_pct").reindex(index=lista_meses, columns=univ)
    # Equity % anterior a la cotización como ETF (histórico del mutual fund en los convertidos): fuera, ANTES del
    # ffill, para que un dato preconversión no se arrastre a meses posteriores
    mes_cot = est.loc[univ, "fecha_cotizacion"].dt.to_period("M")
    pre_cot = pd.DataFrame({i: lista_meses < mes_cot[i] if pd.notna(mes_cot[i]) else np.ones(len(lista_meses), bool)
                            for i in univ}, index=lista_meses)
    conv_cols = est.loc[univ].index[est.loc[univ, "convertido"] == 1]
    control["Equity % preconversión eliminados (convertidos)"] = int((eq[conv_cols].notna() & pre_cot[conv_cols]).sum().sum())
    eq = eq.mask(pre_cot).ffill(limit=EQUITY_FFILL_MESES)
    log(f"- Equity %: último dato disponible, válido como máximo {EQUITY_FFILL_MESES} meses; sin datos anteriores "
        "a la cotización como ETF")

    # ------------------------------------------------------------------ 5. Universo elegible
    log("\n## 5. Universo elegible en cada mes (filtros dinámicos)")
    con_dato = dri.notna().groupby(meses).any().reindex(lista_meses).fillna(False)
    ultimo_habil = pd.Series(dias, index=dias).groupby(meses).max().reindex(lista_meses)
    baja = est.loc[univ, "fecha_baja"]
    sin_baja_aun = pd.DataFrame({i: (ultimo_habil < baja[i]).values if pd.notna(baja[i])
                                 else np.ones(len(lista_meses), bool) for i in univ}, index=lista_meses)
    ult = con_dato & sin_baja_aun
    control["ETF-mes con DRI en el mes pero dados de baja antes del cierre (excluidos)"] = int((con_dato & ~sin_baja_aun).sum().sum())
    filtros = {
        "vivo al cierre del mes": ult.fillna(False),
        f"edad ≥ {EDAD_MIN_MESES} meses": age >= EDAD_MIN_MESES,
        "TNA ≥ 5 M USD alcanzado": tna_alcanzado.fillna(False),
        f"Equity % > {EQUITY_MIN:.0f}": eq > EQUITY_MIN,
        f"regresión válida (≥ {MIN_DIAS_REG} días)": reg["r2"].notna(),
    }
    desde = np.asarray(lista_meses >= pd.Period(PRIMER_MES, "M"))
    eleg = pd.DataFrame(np.repeat(desde[:, None], len(univ), 1), index=lista_meses, columns=univ)
    acum = []
    for nombre, cond in filtros.items():
        eleg &= cond.reindex(index=lista_meses, columns=univ).fillna(False).astype(bool)
        acum.append((nombre, int(eleg.sum().sum())))
    log(f"- Meses desde {PRIMER_MES} (primer mes en que se pueden calcular las 17 características)")
    for nombre, n in acum:
        log(f"- tras '{nombre}': {n:,}")

    # ------------------------------------------------------------------ 6. Panel de características
    target = ra.shift(-1)                                  # realized alpha de t+1
    car = {
        "realized_alpha": ra, "flows": flows_w, "value_added": value_added, "vol_flows": vol_flows,
        "tna": tna_m, "expense_ratio": er_m, "age": age, "manager_tenure": tenure, "turnover": to_m,
        "alpha_tstat": reg["t_alpha"], "mkt_beta_tstat": reg["t_mkt_rf"], "rmw_beta_tstat": reg["t_rmw"],
        "cma_beta_tstat": reg["t_cma"], "smb_beta_tstat": reg["t_smb"], "hml_beta_tstat": reg["t_hml"],
        "mom_beta_tstat": reg["t_mom"], "r2": reg["r2"],
        "spread_medio": spread_m, "prem_disc_abs_medio": pd_abs_m, "prem_disc_vol": pd_vol_m,
        "alpha_reg": reg["b_alpha"], "mkt_beta": reg["b_mkt_rf"], "smb_beta": reg["b_smb"], "hml_beta": reg["b_hml"],
        "rmw_beta": reg["b_rmw"], "cma_beta": reg["b_cma"], "mom_beta": reg["b_mom"],
    }
    filas = eleg.stack()
    idx = filas[filas].index
    bruto = pd.DataFrame(index=idx)
    for c, w in car.items():
        bruto[c] = w.stack(future_stack=True).reindex(idx).values
    bruto["semitransparente"] = est.loc[idx.get_level_values(1), "semitransparente"].values
    bruto["convertido"] = est.loc[idx.get_level_values(1), "convertido"].values
    bruto["target"] = target.stack(future_stack=True).reindex(idx).values
    # Rentabilidad del mes t (DRI de fin de mes): solo para la revisión del tutor, no es un predictor
    bruto["ret_mensual"] = ret_m.stack(future_stack=True).reindex(idx).values
    fuente_eleg = er_fuente_m.stack(future_stack=True).reindex(idx).value_counts()
    control["ETF-mes elegibles con expense ratio del folleto"] = int(fuente_eleg.get("folleto (primer año de vida)", 0))
    control["ETF-mes elegibles sin expense ratio (missing -> 0)"] = int(fuente_eleg.get("missing", 0))
    log("- Fuente del expense ratio en los ETF-mes elegibles: " +
        ", ".join(f"{k} {v:,}" for k, v in fuente_eleg.items()))
    bruto.index.names = ["mes", "isin"]
    bruto = bruto.reset_index()
    bruto["mes"] = bruto["mes"].astype(str)
    # Turnover: el paper no lo winsoriza (opcional, dentro de los elegibles de cada mes)
    if WINSORIZAR_TURNOVER:
        q = bruto.groupby("mes")["turnover"].quantile([WINSOR[0], WINSOR[1]]).unstack()
        lo, hi = bruto["mes"].map(q[WINSOR[0]]), bruto["mes"].map(q[WINSOR[1]])
        bruto["turnover"] = bruto["turnover"].clip(lo, hi)

    # Primer mes con predictores y target completos
    log(f"\n## 6. Panel final\n- Filas (ETF-mes elegibles): {len(bruto):,}; meses: {bruto['mes'].min()} a "
        f"{bruto['mes'].max()}; con target: {int(bruto['target'].notna().sum()):,}")
    # Número de ETFs distintos del panel (Tabla 3.1 de la memoria)
    n_etf = bruto["isin"].nunique()
    n_etf_target = bruto.loc[bruto["target"].notna(), "isin"].nunique()
    log(f"- ETFs distintos en el panel (elegibles al menos un mes): {n_etf:,}; con al menos un mes con target: "
        f"{n_etf_target:,}")
    control["ETFs elegibles al menos un mes"] = n_etf
    control["ETFs con al menos un mes con target"] = n_etf_target

    # ------------------------------------------------------------------ 7. Estandarización e imputación
    estand = bruto.copy()
    for c in BASE + ETF_CONT + REG_EXTRA:
        g = estand.groupby("mes")[c]
        # (media y desviación de la propia sección cruzada del mes: sin información de otros meses)
        estand[c] = (estand[c] - g.transform("mean")) / g.transform("std")
    miss = estand[BASE + ETF_CONT + REG_EXTRA].isna().mean().sort_values(ascending=False)
    log("\n## 7. Estandarización cross-sectional y missing = 0 (como el paper)")
    log("- % de missing por característica antes de imputar: " +
        ", ".join(f"{NOMBRES[c]} {v:.1%}" for c, v in miss.items() if v > 0))
    estand_imp = estand.copy()
    estand_imp[BASE + ETF_CONT + REG_EXTRA] = estand_imp[BASE + ETF_CONT + REG_EXTRA].fillna(0.0)

    # ------------------------------------------------------------------ 8. Salidas
    cols = ["mes", "isin", "target"] + BASE + ETF_CONT + ETF_DUMMY + REG_EXTRA
    # Mismo formato que scaled_annual_data_JFE del paper: una fila por fondo y periodo del TARGET (Date),
    # con el target ("realized alpha") y las características del periodo anterior ("... lagged").
    PAPER = {"target": "realized alpha", "realized_alpha": "realized alpha lagged",
             "alpha_tstat": "alpha (intercept t-stat)", "tna": "total net assets", "expense_ratio": "expense ratio",
             "age": "age", "flows": "flows", "manager_tenure": "manager tenure", "turnover": "turnover ratio",
             "vol_flows": "vol. of flows", "value_added": "value added", "mkt_beta_tstat": "market beta t-stat",
             "rmw_beta_tstat": "profit. beta t-stat", "cma_beta_tstat": "invest. beta t-stat",
             "smb_beta_tstat": "size beta t-stat", "hml_beta_tstat": "value beta t-stat",
             "mom_beta_tstat": "momentum beta t-stat", "r2": "R2"}
    EXTRA_NOMBRES = {"alpha_reg": "alpha (intercept)", "mkt_beta": "market beta", "rmw_beta": "profit. beta",
                     "cma_beta": "invest. beta", "smb_beta": "size beta", "hml_beta": "value beta",
                     "mom_beta": "momentum beta"}
    PAPER = {**PAPER, **EXTRA_NOMBRES}
    orden = list(PAPER.values()) + ETF_CONT + ETF_DUMMY
    out = estand_imp.rename(columns=PAPER)
    out["Date"] = (pd.PeriodIndex(out["mes"], freq="M") + 1).strftime("%Y%m")   # mes del target
    out = out.rename(columns={"isin": "fundno", "mes": "mes_caracteristicas"})
    out[["Date", "fundno", "mes_caracteristicas"] + orden].to_csv(
        OUT / "dataset_ml.csv.gz", index=False, float_format="%.6g", compression="gzip")
    log("- dataset_ml.csv.gz en el formato de scaled_annual_data_JFE del paper: Date = mes del target, "
        "'realized alpha' = target, resto = características del mes anterior estandarizadas")
    bruto[cols].to_csv(OUT / "caracteristicas_brutas.csv.gz", index=False, float_format="%.6g", compression="gzip")
    dataset_trimestral(reg, rex, F, meses, lista_meses, eleg, flows, value_added, vol_flows, tna_m, er_m, to_m,
                       age, tenure)

    por_mes = bruto.groupby("mes").agg(etfs_elegibles=("isin", "size"), con_target=("target", "count"))
    por_mes.to_csv(OUT / "muestra_por_mes.csv")
    log(f"\n## 8. Tamaño muestral\n- ETFs elegibles por mes: mín. {por_mes.etfs_elegibles.min()} "
        f"({por_mes.etfs_elegibles.idxmin()}), mediana {int(por_mes.etfs_elegibles.median())}, "
        f"máx. {por_mes.etfs_elegibles.max()} ({por_mes.etfs_elegibles.idxmax()})")
    for m in ["2021-01", "2022-01", "2023-01", "2024-01", "2025-01", "2026-01", por_mes.index.max()]:
        if m in por_mes.index:
            log(f"    - {m}: {por_mes.loc[m, 'etfs_elegibles']} elegibles, {por_mes.loc[m, 'con_target']} con target")

    # Tabla 1: descriptivos (valores brutos; alphas, flows y ratios en %)
    escala = {"target": 100, "realized_alpha": 100, "flows": 100, "vol_flows": 100,
              "tna": 1e-6, "value_added": 1e-6}
    t1 = []
    for c in ["target"] + BASE + ETF_CONT + ETF_DUMMY:
        s = bruto[c] * escala.get(c, 1)
        t1.append({"variable": NOMBRES[c], "media": s.mean(), "mediana": s.median(), "desv_tipica": s.std(),
                   "obs_ETF_mes": int(s.notna().sum())})
    pd.DataFrame(t1).to_csv(OUT / "tabla1_descriptivos.csv", index=False, float_format="%.4f")
    log("- tabla1_descriptivos.csv: alphas, flows y volatilidad de flows en % mensual; TNA y value added en "
        "millones de USD; expense ratio, turnover, spread y premium/discount en %; age en meses; tenure en años")

    # Fig. 1: correlaciones entre el target y los predictores (estandarizados, antes de imputar)
    corr = estand[["target"] + BASE + ETF_CONT + ETF_DUMMY].corr()
    corr.to_csv(OUT / "correlaciones.csv", float_format="%.3f")
    figura_correlaciones(corr, OUT / "correlaciones.png")
    n_panel, n_betas = exportar_revision_tutor(bruto, reg, est, eleg, dias, meses, lista_meses,
                                               OUT / "revision_tutor.xlsx", r, fac)
    log(f"- revision_tutor.xlsx: percentiles de todas las variables y de las rentabilidades mensuales y diarias "
        f"de los ETFs y del mercado, panel de {n_panel:,} ETF-mes y {n_betas:,} regresiones rolling con sus betas")
    tri = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    top = tri.abs().sort_values(ascending=False).head(5)
    log("\n## 9. Correlaciones (equivalente a la Fig. 1)")
    log("- Mayores correlaciones absolutas entre variables: " +
        "; ".join(f"{NOMBRES[a]} – {NOMBRES[b]} {corr.loc[a, b]:.2f}" for a, b in top.index))
    ct = corr["target"].drop("target")
    log(f"- Correlación del target con los predictores: entre {ct.min():.2f} y {ct.max():.2f} "
        f"(máxima en valor absoluto: {NOMBRES[ct.abs().idxmax()]}, {ct[ct.abs().idxmax()]:.2f})")

    log("\n## 10. Controles")
    log("| Control | Valor |\n| --- | --- |")
    for kk, v in control.items():
        log(f"| {kk} | {v:,} |")
    (OUT / "informe_variables.md").write_text("\n".join(informe), encoding="utf-8")
    return corr


if __name__ == "__main__":
    main()
