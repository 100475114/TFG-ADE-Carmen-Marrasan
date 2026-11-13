"""
TFG - Predicción y selección de ETFs activos con Machine Learning
Script 1: limpieza de la muestra descargada de Morningstar Direct  (versión 5)
-----------------------------------------------------------------------------
Proyecto completo: lee datos_entrada/ y escribe en resultados/datos_limpios/ (rutas en rutas.py).
Entrada : muestra_final.csv (exportación de Morningstar, separador ';', decimales con coma,
          formato "ancho": una columna por fecha). Incluye Asset Alloc Equity % en sus tres
          versiones mensuales: Long, Short y Net.

Cambios de la versión 5 (decisiones de la tutoría de octubre de 2026):
  * Se elimina el paso de Equity % para cortos y apalancamiento: no se mide el porcentaje en acciones
    para excluir ETFs, porque eso eliminaría decisiones de gestión del propio gestor. Los ETFs
    exclusivamente cortos o apalancados se identifican por el NOMBRE (regla apalancado_o_inverso).
    Comprobación: ningún ETF puede tener más del 80 % de sus meses con Equity % Short > 50 % o
    Long > 150 % (si alguno lo cumple, se excluye como corto_o_apalancado_dominante).
    El Equity % Long solo se usa para el filtro mensual de más del 70 % en acciones.
  * Se excluyen por el nombre los ETFs de cannabis y de psicodélicos: rentabilidades atípicas por la
    naturaleza y la regulación del sector.
  * ETFMG US Alternative Harvest ETF se excluye como duplicado de Amplify U.S. Alternative Harvest ETF
    (mismo fondo con dos ISIN; Amplify conserva toda la historia).
  * Newday Ocean Health ETF: el DRI y el DMRI del 31-12-2024 pasan a dato faltante (se duplican el día
    de la liquidación; error).
  * La winsorización del spread y del premium/discount se hace en el script de variables.

Cambios de la versión 4 (revisión del diseño y de la limpieza; los de cortos, apalancamiento y Long > 150 %
quedan sustituidos por la versión 5):
  * Cortos y apalancamiento SIN look-ahead: ya no excluyen al ETF de todo el periodo. El script
    calcula, para cada ETF y mes, cuántos meses lleva acumulados (hasta ese mes) con Short > 5 % y
    con Long > 110 %, y los guarda en panel_mensual. El script de variables lo excluye solo desde
    el mes en que acumula 3 (filtro mensual). Las exclusiones fijas quedan para lo observable desde
    el lanzamiento: tipo de vehículo, estructura legal, nombre y categoría.
  * Equity % (Long, Short, Net) anterior a la cotización como ETF fuera de los paneles limpios, y
    expense ratio y turnover del año de la conversión y anteriores fuera en los convertidos (antes
    solo se hacía en el script de variables).
  * Long > 150 %: dato faltante solo si el ETF no tiene cortos ese mes (Short = 0 o vacío) o si no
    cuadra con Long - Short = Net. Si hay cortos y cuadra, es exposición bruta real con derivados
    y se conserva.
  * El spread igual a 0 se trata como dato no válido, no como imposible: es la forma en que Morningstar
    marca que no tiene la horquilla de ese día. El ETF sí cotiza esos días (tiene premium/discount); el
    informe incluye la comprobación.

Cambios de la versión 3 (tras la tutoría por correo):
  * Se leen Equity % Short y Net. Morningstar deja el Short vacío cuando no hay posiciones cortas
    (en esos meses Long = Net): se completa con 0.
  * Nuevas reglas para ETFs "raros": posiciones cortas en acciones de forma persistente,
    apalancamiento persistente (en la versión 4 pasan a ser filtros mensuales) y derivados sobre la
    cartera (convexity, managed futures, QIS, StocksPLUS, Tactical Enhanced).
  * Nuevos ficheros de apoyo: categorias_morningstar.csv y revision_cortos_apalancamiento.csv.
Salidas (carpeta OUT_DIR):
  etf_estaticos.csv              una fila por ETF: datos fijos, fecha real de cotización, dummies
                                 (convertido, semitransparente) y motivo de exclusión
  panel_diario.csv.gz            formato largo (isin, fecha), solo días hábiles desde 2020 y solo
                                 desde que cada ETF cotiza como ETF: dri, dmri, tna, shares_out,
                                 spread, prem_disc
  panel_mensual.csv.gz           formato largo (isin, mes): equity_pct (Long), equity_short, equity_net,
                                 tal como los da Morningstar, solo desde la cotización como ETF
  categorias_morningstar.csv     nº de ETFs por categoría Morningstar (total, universo, excluidos)
  correcciones_aplicadas.csv     datos puestos a faltante caso a caso (decisiones de la tutoría)
  comprobacion_cortos_apalancamiento.csv  ETFs con algún mes con Short > 50 % o Long > 150 %: qué parte
                                 de sus meses lo cumple (si es más del 80 %, se excluyen)
  panel_anual.csv                formato largo (isin, año): expense_ratio, turnover (desde 2019,
                                 porque se usan con 1 año de retraso)
  historico_preconversion.csv.gz DRI y TNA de los mutual funds antes de convertirse en ETF
                                 (fuera del escenario principal; solo para una posible robustez)
  revisar_valores_extremos.csv   spreads > 10 %, |premium/discount| > 20 %, |rentabilidad| > 25 %:
                                 se conservan en el panel y se listan para decidir caso a caso
  informe_limpieza.md            recuento de cada paso y controles de calidad

Decisiones (ver diseño metodológico y documento de limpieza):
  * Identificador: ISIN; si falta, ticker; si falta, nombre + nº de fila.
  * Morningstar rellena fines de semana y festivos repitiendo el último valor: se eliminan. Los
    festivos son los días laborables que no están en el calendario diario de Ken French; después de
    su última fecha, los días laborables en los que al menos el 95 % de los ETFs no cambia su DRI.
  * Fecha real de cotización = primer día con spread o premium/discount válidos (comprobado: coincide
    con el primer día en que DMRI deja de ser igual al DRI). TNA y shares outstanding NO sirven: en los
    convertidos recogen el histórico del fondo.
  * ETFs convertidos desde mutual funds: en el escenario principal se elimina TODO el histórico anterior
    a la cotización (DRI, DMRI, TNA, shares outstanding). Se guarda aparte por si se quiere una robustez.
  * Solo se ponen a missing los valores imposibles o no válidos. Los extremos pero posibles se marcan
    para revisión.
  * El volumen (Daily Volume Value) NO se exporta: su disponibilidad depende de la liquidación futura
    del ETF (look-ahead a través de los missing). Ver informe.
  * NO se aplican aquí TNA >= 5 M USD, Equity > 70 %, edad mínima ni winsorización: son filtros y transformaciones que se hacen mes a mes al construir las
    características, solo con información disponible en cada mes (como en el paper).
  * Los ETFs excluidos NO se borran: se marcan con 'motivo_exclusion'. Los liquidados y fusionados se
    mantienen (sesgo de supervivencia).
"""
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ============================== CONFIGURACIÓN ==============================
# Rutas del proyecto completo (scripts/rutas.py): datos_entrada/ -> resultados/datos_limpios/
from rutas import DATOS_LIMPIOS, FF5_DIARIO, MUESTRA  # noqa: E402

IN_FILE = MUESTRA
FF_DIARIO = FF5_DIARIO                    # calendario oficial de días hábiles
OUT_DIR = DATOS_LIMPIOS

FECHA_INICIO = pd.Timestamp("2020-01-01")   # corte de series diarias y mensuales
ANIO_INICIO_ANUAL = 2019                      # el dato anual de 2019 se usa en 2020 (retraso de 1 año)
MIN_ETFS_FESTIVO = 50          # nº mínimo de ETFs con dato para declarar festivo un día sin cambios
UMBRAL_FESTIVO = 0.95          # tras la última fecha de Ken French: festivo si >= 95 % de ETFs no cambian
DIAS_CONVERSION = 90           # retraso mínimo (días) entre inicio del DRI y cotización -> conversión

# Valores IMPOSIBLES o NO VÁLIDOS -> missing
SPREAD_MAX_POSIBLE = 200.0     # spread en % del punto medio: no puede ser >= 200 %. El 0 no es válido: es como
                               # Morningstar marca que no tiene la horquilla de ese día (el ETF sí cotiza: tiene
                               # premium/discount), sobre todo en las primeras semanas tras el lanzamiento
PD_MIN_POSIBLE = -100.0        # un precio no puede estar más de un 100 % por debajo del NAV

# Comprobación de ETFs exclusivamente cortos o apalancados (tutoría): los ETFs cortos o apalancados se
# identifican por el nombre; para comprobar que no queda ninguno, ningún ETF puede tener más del
# COMP_FRACCION de sus meses (desde la cotización) con Equity % Short > COMP_CORTO o Long > COMP_LARGO.
COMP_CORTO = 50.0
COMP_LARGO = 150.0
COMP_FRACCION = 0.80

# Duplicados: mismo fondo con dos ISIN (el primero se excluye; el segundo conserva toda la historia)
DUPLICADOS = {"US26924G7557": "US0321086235"}   # ETFMG US Alternative Harvest -> Amplify U.S. Alternative Harvest

# Correcciones caso a caso decididas en la tutoría: (ISIN, fecha, variables, motivo) -> dato faltante
CORRECCIONES = [
    ("US8863645797", "2024-12-31", ("dri", "dmri"),
     "Newday Ocean Health ETF: el DRI y el DMRI se duplican el día de la liquidación (+99,9 %); error"),
]

# Valores EXTREMOS (posibles) -> se conservan y se listan para revisión
SPREAD_EXTREMO = 10.0          # % (la mediana es ~0,065 %)
PD_EXTREMO = 20.0              # |%|
RET_EXTREMO = 0.25             # |rentabilidad diaria DRI|

# Exclusiones por estrategia/vehículo (expresiones regulares sobre el nombre)
EXCLUSIONES_NOMBRE = {
    "vehiculo_no_ETF_estandar": r"NextShares|MacroShares|\bETN\b",
    "apalancado_o_inverso": r"\b[23]x\b|2X Long|Leverage Shares|\bInverse\b|-1x|(?<!Ultra-)\bShort\b|\bBear\b(?!.*Bull)",
    "accion_individual_ADRhedged": r"ADRhedged",
    "opciones_o_cobertura": (
        r"YieldMax|Covered Call|Target Income|Target 15|Trgt 15|Opt ?Inc|Option|"
        r"Inc ?Bl(?:a)?st|Nicholas .*Inc|Overlay Shares|Enhanced Yield|Westwood Salient Enh|"
        r"Infrastructure Capital .*Inc|NEOS|XFUNDS .*Income|Simplify Volt|"
        r"(?<!ADR)[Hh]edged? |Active Hedge|Market Neutral|Absolute Return|130/30"
    ),
    "BDC": r"\bBDC\b",
    "no_renta_variable": r"Duration\b",   # p. ej. CrossingBridge Ultra-Short Duration (renta fija mal clasificada)
    # Cartera de acciones con derivados encima (opciones de protección, futuros, apalancamiento táctico)
    "derivados_sobre_cartera": r"[Cc]onvexity|[Cc]nvxty|[Cc]nxty|\bQ[Ii][Ss]\b|Mgd Futs|Managed Futures|"
                               r"Stocks ?PLUS|Tactical Enh",
    # Cannabis y psicodélicos (tutoría): rentabilidades atípicas por la naturaleza y la regulación del sector
    "cannabis_o_psicodelicos": r"(?i)cannab|cnnbs|marijuana|alternative harvest|psychedel",
}
EXCLUSIONES_CATEGORIA = {
    "categoria_no_RV_EEUU": ["US Fund Global Real Estate", "US Fund Equity Precious Metals"],
    "categoria_activos_digitales": ["US Fund Equity Digital Assets"],
}
ESTRUCTURA_VALIDA = "Open Ended Investment Company"

BLOQUES_DIARIOS = {
    "Daily Return Index": "dri",
    "Daily Market Return Index": "dmri",
    "Net Assets - share class (Daily)": "tna",
    "Shares Outstanding (Daily)": "shares_out",
    "Daily Average Spread": "spread",
    "Daily Premium Discount": "prem_disc",
}
BLOQUES_MENSUALES = {"Asset Alloc Equity % (Long)": "equity_pct",   # # of Stock Holdings: no se usa
                     "Asset Alloc Equity % (Short)": "equity_short",
                     "Asset Alloc Equity % (Net)": "equity_net"}
BLOQUES_ANUALES = {"Annual Report Net Expense Ratio": "expense_ratio", "Turnover Ratio %": "turnover"}
BLOQUE_DESCARTADO = "Daily Volume Value"
# ===========================================================================

informe = []
control = {}   # controles de calidad que se resumen al final del informe


def log(txt=""):
    print(txt)
    informe.append(txt)


def a_numero(s: pd.Series) -> pd.Series:
    """'1.234,56' -> 1234.56 ; '' -> NaN"""
    s = s.astype(str).str.strip()
    s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- 1. Lectura
def leer_csv(path):
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8-sig", newline="") as f:
        filas = list(csv.reader(f, delimiter=";"))
    cab = [re.sub(r"\s+", " ", c).strip() for c in filas[0]]
    datos, malas = [], []
    for i, fila in enumerate(filas[1:], start=2):
        if fila and fila[0] == "Summary Statistics":   # bloque de estadísticas de Morningstar: fin de los ETFs
            break
        if not fila or all(c == "" for c in fila):
            continue
        if len(fila) != len(cab):                      # fila defectuosa: se registra y se sigue leyendo
            malas.append((i, fila[0][:60], len(fila)))
            continue
        datos.append(fila)
    return pd.DataFrame(datos, columns=cab), malas


def columnas_bloque(df, prefijo, patron_fecha):
    cols, fechas = [], []
    for c in df.columns:
        if c.startswith(prefijo + " "):
            m = re.search(patron_fecha, c[len(prefijo):])
            if m:
                cols.append(c)
                fechas.append(m.group(0))
    return cols, fechas


def bloque_numerico(df, prefijo, patron_fecha, convertir_fecha):
    """Bloque de series temporales -> DataFrame (ETF x fecha), columnas ORDENADAS cronológicamente."""
    cols, fechas = columnas_bloque(df, prefijo, patron_fecha)
    b = df[cols].apply(a_numero)
    b.columns = [convertir_fecha(x) for x in fechas]
    b.index = df["isin"]
    b = b.loc[:, ~b.columns.duplicated()]
    return b.sort_index(axis=1)


def primer_dato(b):
    hay = b.notna()
    return hay.idxmax(axis=1).where(hay.any(axis=1))


def ultimo_dato(b):
    hay = b.notna().iloc[:, ::-1]
    return hay.idxmax(axis=1).where(hay.any(axis=1))


def paneles_mensuales(df, mes_cot, convertidos):
    """Equity % Long, Short y Net mensuales desde 2020, tal como los da Morningstar, pero solo desde la
    cotización como ETF (en los convertidos, fuera el histórico del mutual fund; sin fecha de cotización,
    fuera todo: el ETF se excluye del universo). Versión 5: no se corrige ni se usa para excluir ETFs; el Long
    sirve para el filtro mensual de más del 70 % en acciones y Long y Short para la comprobación de ETFs
    exclusivamente cortos o apalancados."""
    b = {}
    for pref, nombre in BLOQUES_MENSUALES.items():
        x = bloque_numerico(df, pref, r"\d{4}-\d{2}", lambda v: pd.Period(v, "M"))
        b[nombre] = x.loc[:, x.columns >= pd.Period(FECHA_INICIO, "M")]
    cols = b["equity_pct"].columns
    for k in b:
        b[k] = b[k].reindex(columns=cols)
    L = b["equity_pct"]
    mc = mes_cot.reindex(L.index)
    mc_ord = np.array([p.ordinal if pd.notna(p) else np.inf for p in mc], dtype=float)
    col_ord = np.array([p.ordinal for p in cols], dtype=float)
    pre = pd.DataFrame(col_ord[None, :] < mc_ord[:, None], index=L.index, columns=cols)
    es_conv = L.index.isin(list(convertidos))
    control["Equity % (Long) anterior a la cotización como ETF eliminado: convertidos (mutual fund)"] = \
        int((L.notna() & pre).loc[es_conv].sum().sum())
    control["Equity % (Long) anterior a la cotización como ETF eliminado: resto"] = \
        int((L.notna() & pre).loc[~es_conv].sum().sum())
    return {k: v.mask(pre) for k, v in b.items()}


# --------------------------------------------------------------------------- main
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log("# Informe de limpieza de la muestra (versión 5)\n")
    log("## 1. Lectura e identificación")
    df, malas = leer_csv(IN_FILE)
    log(f"- ETFs leídos: **{len(df)}**; filas defectuosas saltadas y registradas: {len(malas)}")
    for m in malas:
        log(f"    - fila {m[0]}: '{m[1]}' ({m[2]} campos)")
    control["Filas defectuosas en el CSV"] = len(malas)

    # Identificador único: ISIN -> ticker -> nombre + nº de fila
    sin_isin = df["ISIN"].str.strip() == ""
    df["isin"] = np.where(~sin_isin, df["ISIN"].str.strip(),
                 np.where(df["Ticker"].str.strip() != "", "TICKER_" + df["Ticker"].str.strip(),
                          "FILA" + (df.index + 2).astype(str) + "_" + df["Name"].str.replace(r"\W+", "_", regex=True)))
    control["ETFs sin ISIN (identificados por ticker o nº de fila)"] = int(sin_isin.sum())
    log(f"- ETFs sin ISIN: {int(sin_isin.sum())} ({', '.join(df.loc[sin_isin, 'Name'])})")

    # ISIN repetido (p. ej. registros "{mg}" de fusiones con 1 día de datos): se conserva el de más datos
    if not df["isin"].is_unique:
        cols_dri, _ = columnas_bloque(df, "Daily Return Index", r"\d{4}-\d{2}-\d{2}")
        df["_n"] = (df[cols_dri] != "").sum(axis=1)
        rep = df[df["isin"].duplicated(keep=False)].sort_values("_n")
        n_fuera = len(rep) - rep["isin"].nunique()
        df = df.sort_values("_n", ascending=False).drop_duplicates("isin").sort_index().drop(columns="_n")
        log(f"- ISIN repetidos: se conserva el registro con más datos; eliminados {n_fuera} "
            f"({', '.join(rep.Name.iloc[:n_fuera])})")
    assert df["isin"].is_unique, "Hay identificadores duplicados"
    dup = df.loc[df["Name"].duplicated(keep=False), "Name"]
    if len(dup):
        log(f"- Nombres repetidos con ISIN distinto (ETFs distintos): {', '.join(sorted(set(dup)))}")

    # ------------------------------------------------------------------- 2. Series diarias
    log("\n## 2. Series diarias: periodo y calendario")
    pf_dia = r"\d{4}-\d{2}-\d{2}"
    diarios = {k: bloque_numerico(df, p, pf_dia, pd.Timestamp) for p, k in BLOQUES_DIARIOS.items()}
    fechas = diarios["dri"].columns
    for b in diarios.values():
        assert b.columns.equals(fechas), "Los bloques diarios no tienen las mismas fechas"

    # Corte desde FECHA_INICIO
    antes = fechas < FECHA_INICIO
    n_antes = int(sum(b.loc[:, antes].notna().sum().sum() for b in diarios.values()))
    for k in diarios:
        diarios[k] = diarios[k].loc[:, ~antes]
    fechas = diarios["dri"].columns
    control["Observaciones diarias anteriores a 2020 eliminadas"] = n_antes
    log(f"- Observaciones diarias anteriores a {FECHA_INICIO.date()} eliminadas: {n_antes} "
        f"(primera fecha del fichero: {fechas.min().date()})")

    # Calendario: fines de semana y festivos rellenados por Morningstar.
    # 1) Hasta la última fecha del fichero diario de Ken French se usa su calendario (días hábiles de CRSP).
    # 2) Después, festivo = día laborable en el que >= 95 % de los ETFs con dato no cambian su DRI.
    #    (Exigir que no cambie NINGÚN ETF no basta: unos pocos ETFs con datos erróneos "cambian" en festivos.)
    laborables = fechas[fechas.dayofweek < 5]
    dri_lab = diarios["dri"][laborables]
    cambia = (dri_lab.diff(axis=1) != 0) & dri_lab.notna() & dri_lab.shift(axis=1).notna()
    n_par = (dri_lab.notna() & dri_lab.shift(axis=1).notna()).sum()
    frac_sin_cambio = 1 - cambia.sum() / n_par.replace(0, np.nan)
    det = [d for d in laborables[1:] if n_par[d] >= MIN_ETFS_FESTIVO and frac_sin_cambio[d] >= UMBRAL_FESTIVO]
    if FF_DIARIO.exists():
        ff = pd.read_csv(FF_DIARIO, skiprows=3, dtype=str)
        ff = ff[ff.iloc[:, 0].str.strip().str.fullmatch(r"\d{8}")]
        dias_ff = pd.DatetimeIndex(pd.to_datetime(ff.iloc[:, 0].str.strip()))
        fin_ff = dias_ff.max()
        festivos = [d for d in laborables if (d <= fin_ff and d not in dias_ff) or (d > fin_ff and d in det)]
        of = set(d for d in festivos if d <= fin_ff)
        dt = set(d for d in det if d <= fin_ff)
        log(f"- Calendario oficial de Ken French (CRSP) hasta {fin_ff.date()}; después, detección por datos. "
            f"Control de la detección: encuentra {len(dt & of)} de los {len(of)} festivos oficiales y "
            f"marca {len(dt - of)} días hábiles por error.")
    else:
        festivos = det
        log("- AVISO: sin fichero de Ken French; festivos detectados solo con los datos.")
    habiles = laborables.difference(pd.DatetimeIndex(festivos))
    control["Festivos eliminados"] = len(festivos)
    log(f"- Días naturales: {len(fechas)}; fines de semana eliminados: {len(fechas) - len(laborables)}; "
        f"festivos eliminados: {len(festivos)}; **días hábiles: {len(habiles)}** "
        f"({habiles.min().date()} a {habiles.max().date()})")
    for k in diarios:
        diarios[k] = diarios[k][habiles]
    obs_inicial = {k: int(b.notna().sum().sum()) for k, b in diarios.items()}

    # ------------------------------------------------------------------- 3. Valores imposibles
    log("\n## 3. Valores imposibles o no válidos puestos a missing (antes de calcular la fecha de cotización)")
    def imposible(nombre, cond, texto):
        n = int(cond.sum().sum())
        diarios[nombre] = diarios[nombre].mask(cond)
        log(f"- {texto}: {n}")
        control[f"Imposibles o no válidos a missing: {texto}"] = n
    # Spread = 0: Morningstar no tiene la horquilla de ese día y registra 0. Comprobaciones: ¿el ETF ya cotizaba ese
    # día (tiene premium/discount)? ¿cuántos ETFs tienen todos sus ceros antes de su primer spread positivo?
    sp = diarios["spread"]
    cero, pos = sp <= 0, sp > 0
    cero_cotizando = int((cero & diarios["prem_disc"].notna()).sum().sum())
    primer_pos = pos.idxmax(axis=1).where(pos.any(axis=1))
    ult_cero = cero.iloc[:, ::-1].idxmax(axis=1).where(cero.any(axis=1))
    con_ceros = cero.any(axis=1)
    todos_antes = con_ceros & primer_pos.notna() & (ult_cero < primer_pos)
    n_cero = int(cero.sum().sum())
    imposible("spread", cero, "spread ≤ 0 % (no válido: Morningstar no tiene la horquilla de ese día)")
    log(f"    comprobación: {cero_cotizando} de los {n_cero} ceros caen en días con premium/discount (el ETF ya "
        f"cotizaba); {int(con_ceros.sum())} ETFs tienen algún spread 0 y en {int(todos_antes.sum())} de ellos todos "
        "los ceros son anteriores a su primer spread positivo (primeras semanas tras el lanzamiento)")
    control["   spreads 0 en días con premium/discount (el ETF ya cotizaba)"] = cero_cotizando
    control["   ETFs con spread 0 / con todos los ceros antes del primer spread positivo"] = \
        f"{int(con_ceros.sum())} / {int(todos_antes.sum())}"
    imposible("spread", diarios["spread"] >= SPREAD_MAX_POSIBLE, f"spread ≥ {SPREAD_MAX_POSIBLE:.0f} %")
    imposible("prem_disc", diarios["prem_disc"] <= PD_MIN_POSIBLE, f"premium/discount ≤ {PD_MIN_POSIBLE:.0f} %")
    for k, t in (("tna", "TNA"), ("shares_out", "shares outstanding"), ("dri", "DRI"), ("dmri", "DMRI")):
        imposible(k, diarios[k] <= 0, f"{t} ≤ 0")

    # ------------------------------------------------------------------- 4. Datos estáticos
    est = pd.DataFrame({
        "isin": df["isin"], "isin_original": df["ISIN"], "nombre": df["Name"], "ticker": df["Ticker"],
        "categoria_ms": df["Morningstar Category"], "grupo_categoria_us": df["US Category Group"],
        "estructura_legal": df["Fund Legal Structure"], "tipo_estrategia_activa": df["Active/Passive Strategy Type"],
        "gestora": df["Firm Name"],
        "fecha_inception": pd.to_datetime(df["Inception Date"].replace("", None)),
        "fecha_baja": pd.to_datetime(df["Obsolete Date"].replace("", None)),
        "tipo_baja": df["Obsolete Type"].replace("", None),
        "semitransparente": (df["Active Non Transparent"] == "Yes").astype(int),
        "er_folleto_actual": a_numero(df["Prospectus Net Expense Ratio"]),
        "historial_gestores": df["Manager History"],
    }).set_index("isin")
    # Morningstar sigue rellenando el DMRI (y otras series) después de la baja del ETF: se corta
    baja_f = est["fecha_baja"].reindex(diarios["dri"].index)
    post = pd.DataFrame(habiles.values[None, :] > baja_f.values[:, None], index=baja_f.index, columns=habiles)
    n_post = 0
    for k in diarios:
        n_post += int(diarios[k].where(post).notna().sum().sum())
        diarios[k] = diarios[k].mask(post)
    control["Observaciones posteriores a la fecha de baja eliminadas (valores rellenados)"] = n_post
    log(f"- Observaciones posteriores a la fecha de baja (liquidación/fusión) eliminadas: {n_post}")

    # Correcciones caso a caso decididas en la tutoría (errores evidentes revisados uno a uno)
    corr = []
    for isin, fecha, variables, motivo_c in CORRECCIONES:
        f = pd.Timestamp(fecha)
        for v in variables:
            if isin in diarios[v].index and f in diarios[v].columns and pd.notna(diarios[v].at[isin, f]):
                corr.append({"isin": isin, "fecha": fecha, "variable": v, "valor_original": diarios[v].at[isin, f],
                             "motivo": motivo_c})
                diarios[v].at[isin, f] = np.nan
    pd.DataFrame(corr, columns=["isin", "fecha", "variable", "valor_original", "motivo"]).to_csv(
        OUT_DIR / "correcciones_aplicadas.csv", index=False)
    control["Correcciones caso a caso (tutoría): datos puestos a faltante"] = len(corr)
    log(f"- Correcciones caso a caso decididas en la tutoría: {len(corr)} datos a faltante "
        "(detalle en correcciones_aplicadas.csv)")

    # Fechas del DRI tal como viene de Morningstar (solo para detectar conversiones y diagnósticos).
    # Las fechas utilizables (primer_dato_dri / ultimo_dato_dri) se recalculan tras todos los cortes.
    est["primer_dato_dri_original"] = primer_dato(diarios["dri"])
    est["ultimo_dato_dri_original"] = ultimo_dato(diarios["dri"])

    # ------------------------------------------------------------------- 5. Cotización y conversiones
    log("\n## 4. Fecha real de cotización y ETFs convertidos desde mutual funds")
    mercado = diarios["spread"].notna() | diarios["prem_disc"].notna()
    est["fecha_cotizacion"] = mercado.idxmax(axis=1).where(mercado.any(axis=1))
    est["convertido"] = ((est["fecha_cotizacion"] - est["primer_dato_dri_original"]).dt.days > DIAS_CONVERSION).astype(int)
    n_conv = int(est["convertido"].sum())
    control["ETFs convertidos desde mutual funds"] = n_conv
    log(f"- Convertidos (cotizan > {DIAS_CONVERSION} días después del inicio de su DRI): **{n_conv}**")

    # Escenario principal: fuera todo el histórico anterior a la cotización de los convertidos
    conv = est.index[est["convertido"] == 1]
    cot = est.loc[conv, "fecha_cotizacion"]
    pre = pd.DataFrame(habiles.values[None, :] < cot.values[:, None], index=conv, columns=habiles)
    guardado = []
    for k in ("dri", "tna"):
        s = diarios[k].loc[conv].where(pre).stack().dropna()
        s.name = k
        guardado.append(s)
    hist = pd.concat(guardado, axis=1)
    hist.index.names = ["isin", "fecha"]
    hist.reset_index().to_csv(OUT_DIR / "historico_preconversion.csv.gz", index=False,
                              float_format="%.6g", compression="gzip")
    n_pre = 0
    for k in ("dri", "dmri", "tna", "shares_out", "spread", "prem_disc"):
        sub = diarios[k].loc[conv]
        n_pre += int(sub.where(pre).notna().sum().sum())
        diarios[k].loc[conv] = sub.mask(pre)
    control["Observaciones del mutual fund previo a la conversión eliminadas"] = n_pre
    log(f"- Convertidos: observaciones anteriores a la conversión eliminadas: {n_pre} "
        "(DRI y TNA guardados en historico_preconversion.csv.gz)")
    # Resto de ETFs: también fuera todo lo anterior a su primer dato de mercado (días previos a cotizar).
    # Si no tienen fecha de cotización se quedan como están: se excluyen del universo más abajo.
    no_conv = est.index[(est["convertido"] == 0) & est["fecha_cotizacion"].notna()]
    cot_nc = est.loc[no_conv, "fecha_cotizacion"]
    pre_nc = pd.DataFrame(habiles.values[None, :] < cot_nc.values[:, None], index=no_conv, columns=habiles)
    n_pre_nc, etfs_nc = 0, 0
    for k in ("dri", "dmri", "tna", "shares_out", "spread", "prem_disc"):
        sub = diarios[k].loc[no_conv]
        quita = sub.where(pre_nc).notna()
        n_pre_nc += int(quita.sum().sum())
        if k == "dri":
            etfs_nc = int(quita.any(axis=1).sum())
        diarios[k].loc[no_conv] = sub.mask(pre_nc)
    control["No convertidos: observaciones previas al primer dato de mercado eliminadas"] = n_pre_nc
    control["   ETFs no convertidos afectados (DRI)"] = etfs_nc
    log(f"- No convertidos: observaciones previas al primer dato de mercado eliminadas: {n_pre_nc} "
        f"({etfs_nc} ETFs con DRI antes de su primer spread o premium/discount)")

    sin_cot = est["fecha_cotizacion"].isna() & est["primer_dato_dri_original"].notna()

    # Primer y último dato UTILIZABLE en el estudio (después de cortar por baja y por cotización).
    # Es la fecha que debe usarse para la edad y el historial disponible en el siguiente script.
    est["primer_dato_dri"] = primer_dato(diarios["dri"])
    est["ultimo_dato_dri"] = ultimo_dato(diarios["dri"])
    cambia = (est["primer_dato_dri"] != est["primer_dato_dri_original"]) & est["primer_dato_dri_original"].notna()
    control["ETFs cuyo primer dato utilizable cambia tras los cortes"] = int(cambia.sum())
    log(f"- primer_dato_dri recalculado tras los cortes: cambia en {int(cambia.sum())} ETFs "
        "(se conserva la fecha original en primer_dato_dri_original)")
    control["ETFs con DRI pero sin fecha de cotización verificable"] = int(sin_cot.sum())
    log(f"- ETFs con DRI pero sin ningún spread ni premium/discount (cotización no verificable): "
        f"{int(sin_cot.sum())} ({', '.join(est.loc[sin_cot, 'nombre'])})")

    # ------------------------------------------------------------------- 6. Valores extremos (se marcan)
    log("\n## 5. Valores extremos (posibles): se conservan y se listan para revisión")
    rev = []
    def extremo(nombre, cond, texto):
        s = diarios[nombre].where(cond).stack().dropna()
        log(f"- {texto}: {len(s)}")
        control[f"Extremos marcados: {texto}"] = len(s)
        if len(s):
            t = s.reset_index()
            t.columns = ["isin", "fecha", "valor"]
            t["variable"] = nombre if nombre != "dri" else "rentabilidad_dri"
            rev.append(t)
    extremo("spread", diarios["spread"] > SPREAD_EXTREMO, f"spread > {SPREAD_EXTREMO:.0f} %")
    extremo("prem_disc", diarios["prem_disc"].abs() > PD_EXTREMO, f"|premium/discount| > {PD_EXTREMO:.0f} %")
    ret = diarios["dri"] / diarios["dri"].shift(axis=1) - 1
    s = ret.where(ret.abs() > RET_EXTREMO).stack().dropna()
    log(f"- |rentabilidad diaria DRI| > {RET_EXTREMO:.0%}: {len(s)}")
    control[f"Extremos marcados: |rentabilidad DRI| > {RET_EXTREMO:.0%}"] = len(s)
    if len(s):
        t = s.reset_index()
        t.columns = ["isin", "fecha", "valor"]
        t["variable"] = "rentabilidad_dri"
        rev.append(t)
    if rev:
        rv = pd.concat(rev)
        rv["nombre"] = est.loc[rv["isin"], "nombre"].values
        rv[["isin", "nombre", "variable", "fecha", "valor"]].sort_values(["variable", "isin", "fecha"]) \
            .to_csv(OUT_DIR / "revisar_valores_extremos.csv", index=False)

    # ------------------------------------------------------------------- 7. Exclusiones
    mens = paneles_mensuales(df, est["fecha_cotizacion"].dt.to_period("M"), set(conv))
    # Comprobación de ETFs exclusivamente cortos o apalancados (el Short vacío es que no hay cortos)
    L = mens["equity_pct"]
    S = mens["equity_short"].fillna(0).where(L.notna())
    n_meses = L.notna().sum(axis=1)
    m_corto, m_largo = (S > COMP_CORTO).sum(axis=1), (L > COMP_LARGO).sum(axis=1)
    m_alguno = ((S > COMP_CORTO) | (L > COMP_LARGO)).sum(axis=1)
    fraccion = (m_alguno / n_meses.replace(0, np.nan)).reindex(est.index)

    log("\n## 6. Exclusiones por tipo de vehículo o estrategia (marcadas, no borradas)")
    motivo = pd.Series("", index=est.index)
    def marcar(cond, etiqueta):
        cond = cond.reindex(est.index).fillna(False).astype(bool)
        nuevos = cond & (motivo == "")
        motivo[nuevos] = etiqueta
        control[f"Excluidos: {etiqueta}"] = int(nuevos.sum())
        extra = f" ({int(nuevos.sum())} no excluidos ya por un motivo anterior)" if nuevos.sum() != cond.sum() else ""
        log(f"- {etiqueta}: {int(cond.sum())} ETFs{extra}")
    marcar(pd.Series(est.index.isin(list(DUPLICADOS)), index=est.index), "duplicado")
    marcar(est["tipo_estrategia_activa"].str.contains("Passive", case=False), "clasificado_como_pasivo")
    marcar(est["estructura_legal"] != ESTRUCTURA_VALIDA, "estructura_legal_no_ETF")
    for etiqueta, patron in EXCLUSIONES_NOMBRE.items():
        marcar(est["nombre"].str.contains(patron, regex=True), etiqueta)
    for etiqueta, cats in EXCLUSIONES_CATEGORIA.items():
        marcar(est["categoria_ms"].isin(cats), etiqueta)
    marcar(fraccion > COMP_FRACCION, "corto_o_apalancado_dominante")
    log(f"    (comprobación: más del {COMP_FRACCION:.0%} de sus meses con Equity % Short > {COMP_CORTO:.0f} % o "
        f"Long > {COMP_LARGO:.0f} %; los cortos y apalancados se identifican por el nombre)")
    marcar(est["primer_dato_dri"].isna(), "sin_datos_diarios_desde_2020")
    marcar(sin_cot, "sin_fecha_cotizacion_verificable")
    vc = est["tipo_estrategia_activa"].replace("", "(vacío)").value_counts()
    log(f"- Comprobación de gestión activa (Active/Passive Strategy Type): "
        f"{', '.join(f'{k} {v}' for k, v in vc.items())}. Ningún ETF clasificado como pasivo; los vacíos "
        "proceden del filtro 'Actively Managed = Yes' de la descarga.")
    est["motivo_exclusion"] = motivo.replace("", None)
    est["universo_principal"] = est["motivo_exclusion"].isna().astype(int)
    n_univ = int(est["universo_principal"].sum())
    n_baja = int(est.loc[est.universo_principal == 1, "tipo_baja"].notna().sum())
    control["ETFs en el universo principal"] = n_univ
    control["   de ellos liquidados o fusionados"] = n_baja
    log(f"- **ETFs en el universo principal: {n_univ}** (liquidados o fusionados: {n_baja})")
    # Categorías Morningstar: para revisar con el tutor
    cat = pd.crosstab(est["categoria_ms"], est["universo_principal"]).reindex(columns=[1, 0], fill_value=0)
    cat.columns = ["universo", "excluidos"]
    cat.insert(0, "total", cat.sum(axis=1))
    cat["grupo_categoria_us"] = est.groupby("categoria_ms")["grupo_categoria_us"].first()
    cat = cat.sort_values("total", ascending=False)
    cat.to_csv(OUT_DIR / "categorias_morningstar.csv")
    log(f"- Categorías Morningstar: {len(cat)} (detalle en categorias_morningstar.csv)")

    # Comprobación de cortos y apalancamiento: ETFs con algún mes con Short > 50 % o Long > 150 %
    comp = pd.DataFrame({
        "nombre": est["nombre"],
        "meses_con_dato": n_meses.reindex(est.index).fillna(0).astype(int),
        f"meses_corto>{COMP_CORTO:.0f}": m_corto.reindex(est.index).fillna(0).astype(int),
        f"meses_largo>{COMP_LARGO:.0f}": m_largo.reindex(est.index).fillna(0).astype(int),
        "fraccion_meses": fraccion.round(3),
        "motivo_exclusion": est["motivo_exclusion"],
    })
    comp = comp[comp["fraccion_meses"] > 0].sort_values("fraccion_meses", ascending=False)
    comp.to_csv(OUT_DIR / "comprobacion_cortos_apalancamiento.csv")
    n_sup = int((comp["fraccion_meses"] > COMP_FRACCION).sum())
    control[f"ETFs con algún mes con Short > {COMP_CORTO:.0f} % o Long > {COMP_LARGO:.0f} % (comprobación)"] = len(comp)
    control[f"   de ellos con más del {COMP_FRACCION:.0%} de sus meses (se excluyen)"] = n_sup
    log(f"- Comprobación de cortos y apalancamiento: {len(comp)} ETFs tienen algún mes con Short > "
        f"{COMP_CORTO:.0f} % o Long > {COMP_LARGO:.0f} %; {n_sup} lo cumplen en más del {COMP_FRACCION:.0%} de sus "
        f"meses (máximo: {comp['fraccion_meses'].max():.0%}). Detalle en comprobacion_cortos_apalancamiento.csv")

    # ------------------------------------------------------------------- 8. Panel diario
    partes = []
    for k, b in diarios.items():
        s = b.stack().dropna()
        s.name = k
        partes.append(s)
    panel = pd.concat(partes, axis=1)
    panel.index.names = ["isin", "fecha"]
    panel = panel.reset_index()
    panel.to_csv(OUT_DIR / "panel_diario.csv.gz", index=False, float_format="%.6g", compression="gzip")
    log(f"\n## 7. Ficheros generados\n- panel_diario.csv.gz: {len(panel):,} filas (ETF × día hábil)")
    obs_final = {k: int(b.notna().sum().sum()) for k, b in diarios.items()}

    # ------------------------------------------------------------------- 9. Panel mensual (Equity %)
    pm = []
    for nombre, b in mens.items():
        s = b.stack().dropna()
        s.name = nombre
        pm.append(s)
    pm = pd.concat(pm, axis=1)
    pm.index.names = ["isin", "mes"]
    pm.reset_index().to_csv(OUT_DIR / "panel_mensual.csv.gz", index=False, compression="gzip")
    log(f"- panel_mensual.csv.gz: {len(pm):,} filas (Equity % Long, Short y Net mensuales desde la cotización "
        "como ETF; # of Stock Holdings no se usa)")
    log("- categorias_morningstar.csv, comprobacion_cortos_apalancamiento.csv, correcciones_aplicadas.csv")

    # ------------------------------------------------------------------- 10. Panel anual
    pa = []
    for pref, nombre in BLOQUES_ANUALES.items():
        b = bloque_numerico(df, pref, r"Year\d{4}", lambda x: int(x[4:]))
        b = b.loc[:, b.columns >= ANIO_INICIO_ANUAL]
        control[f"{nombre} < 0 puestos a missing"] = int((b < 0).sum().sum())
        b = b.mask(b < 0)
        # Convertidos: fuera el año de la conversión y los anteriores (la memoria de ese año mezcla meses como
        # mutual fund). El script de variables lo vuelve a comprobar.
        anio_conv = est["fecha_cotizacion"].dt.year.where(est["convertido"] == 1).reindex(b.index)
        pre_conv = pd.DataFrame(np.asarray(b.columns)[None, :] <= anio_conv.values[:, None], index=b.index,
                                columns=b.columns)
        control[f"{nombre} del año de conversión o anteriores eliminados (convertidos)"] = int((b.notna() & pre_conv).sum().sum())
        b = b.mask(pre_conv)
        s = b.stack().dropna()
        s.name = nombre
        pa.append(s)
    pa = pd.concat(pa, axis=1)
    pa.index.names = ["isin", "anio"]
    pa.reset_index().to_csv(OUT_DIR / "panel_anual.csv", index=False)
    log(f"- panel_anual.csv: {len(pa):,} filas (expense ratio y turnover {ANIO_INICIO_ANUAL}–2025; "
        "se usarán con 1 año de retraso)")
    log("- historico_preconversion.csv.gz, revisar_valores_extremos.csv, etf_estaticos.csv")

    # ------------------------------------------------------------------- 11. Volumen: diagnóstico
    vol = bloque_numerico(df, BLOQUE_DESCARTADO, pf_dia, pd.Timestamp)
    vol = vol.reindex(columns=habiles)
    con_dri = est["primer_dato_dri_original"].notna()
    baja = est["tipo_baja"].notna()
    sin_vol = ~vol.notna().any(axis=1).reindex(est.index).fillna(False)
    log("\n## 8. Variable descartada: volumen negociado (Daily Volume Value)")
    log(f"- ETFs con DRI y sin ningún dato de volumen: activos {int((con_dri & ~baja & sin_vol).sum())} de "
        f"{int((con_dri & ~baja).sum())}; liquidados/fusionados {int((con_dri & baja & sin_vol).sum())} de "
        f"{int((con_dri & baja).sum())}.")
    filas = []
    per = habiles.to_period("M")
    for p in pd.period_range(habiles.min(), habiles.max() - pd.DateOffset(months=12), freq="M"):
        sel = per == p
        cotiza = mercado[habiles].loc[:, sel].any(axis=1) & diarios["dri"].loc[:, sel].notna().any(axis=1)
        falta = ~vol.loc[:, sel].notna().any(axis=1)
        fin = p.to_timestamp(how="end")
        liq = (est["fecha_baja"] > fin) & (est["fecha_baja"] <= fin + pd.DateOffset(months=12))
        idx = cotiza[cotiza].index
        filas.append(pd.DataFrame({"falta": falta[idx].values, "liq": liq.reindex(idx).values}))
    t = pd.concat(filas).groupby("falta")["liq"].agg(["mean", "size"])
    for k, row in t.iterrows():
        log(f"- Volumen {'AUSENTE' if k else 'disponible'} en el mes: P(baja en los 12 meses siguientes) = "
            f"{row['mean']:.1%} (n = {int(row['size']):,} ETF-mes)")
    log("- Conclusión: la disponibilidad del volumen depende de la desaparición futura del ETF; se excluye.")

    # ------------------------------------------------------------------- 12. Controles de calidad
    log("\n## 9. Controles de calidad")
    log("| Control | Valor |\n| --- | --- |")
    for k, v in control.items():
        log(f"| {k} | {v:,} |" if isinstance(v, (int, np.integer)) else f"| {k} | {v} |")
    log("\n| Variable diaria | Obs. tras calendario | Obs. finales |\n| --- | --- | --- |")
    for k in diarios:
        log(f"| {k} | {obs_inicial[k]:,} | {obs_final[k]:,} |")

    est.reset_index().to_csv(OUT_DIR / "etf_estaticos.csv", index=False)
    (OUT_DIR / "informe_limpieza.md").write_text("\n".join(informe), encoding="utf-8")


if __name__ == "__main__":
    main()
