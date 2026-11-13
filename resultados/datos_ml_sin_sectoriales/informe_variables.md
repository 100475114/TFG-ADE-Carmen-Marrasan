# Informe de construcción del target y los predictores

- ROBUSTEZ: universo sin Sector Equity (248 ETFs fuera; quedan 661)
## 1. Factores y calendario
- Factores FF5 + Momentum diarios de Ken French (en %, pasados a decimal): 2020-01-02 a 2026-08-31 (1674 días). Los datos de los ETFs posteriores a la última fecha de factores no se usan.
- Días del panel sin factores (posteriores a 2026-08-31): 21
- Rentabilidades diarias en exceso (DRI): 424,861 observaciones válidas

## 2. Regresión FF5+MOM rolling (12 meses diarios, mínimo 210 días)
- Regresiones válidas (ETF × mes con ≥ 210 días): 14,850

## 3. Realized alpha mensual (betas de la ventana que termina en m-1, agregación: suma)
- Agregación de los alphas diarios: suma (código del paper: suma). Comparación con la alternativa: correlación 0.9841, diferencia media absoluta 2.02 pb
- ETF-mes con realized alpha (≥ 83% de días válidos en el mes): 14,183

## 4. Características mensuales
- Flows (fórmula del paper, winsorizados P1–P99 cada mes): 18,899 ETF-mes; volatilidad de flows (12 meses, mín. 10): 14,171
- Expense ratio y turnover anuales iguales a 0 pasados a dato faltante (tutoría): 8 y 15 datos anuales; si hay una memoria anterior, se usa esa
- Expense ratio y turnover: la memoria anual del año A se usa desde abril de A+1, cuando ya es pública (Rule 30e-1: envío a los partícipes en 60 días; Form N-CSR: registro en la SEC en 10 días más). Comprobado que ningún mes usa una memoria posterior. Supuesto: Morningstar fecha cada dato anual con el año en que cierra el ejercicio
- Manager tenure reconstruido desde Manager History: 24,544 ETF-mes
- Bloque ETF: spread, |premium/discount| y volatilidad del premium/discount winsorizados cada mes al 1% y al 99% (como los flows)
- Equity %: último dato disponible, válido como máximo 12 meses; sin datos anteriores a la cotización como ETF

## 5. Universo elegible en cada mes (filtros dinámicos)
- Meses desde 2021-01 (primer mes en que se pueden calcular las 17 características)
- tras 'vivo al cierre del mes': 19,533
- tras 'edad ≥ 12 meses': 13,757
- tras 'TNA ≥ 5 M USD alcanzado': 13,407
- tras 'Equity % > 70': 13,278
- tras 'regresión válida (≥ 210 días)': 13,278
- Fuente del expense ratio en los ETF-mes elegibles: última memoria anual publicada 11,692, missing 1,527, penúltima memoria anual publicada 59

## 6. Panel final
- Filas (ETF-mes elegibles): 13,278; meses: 2021-01 a 2026-08; con target: 12,863

## 7. Estandarización cross-sectional y missing = 0 (como el paper)
- % de missing por característica antes de imputar: turnover 11.7%, value added 11.6%, expense ratio 11.5%, volatilidad flows 2.1%, spread medio 0.2%, flows 0.2%, TNA 0.1%
- dataset_ml.csv.gz en el formato de scaled_annual_data_JFE del paper: Date = mes del target, 'realized alpha' = target, resto = características del mes anterior estandarizadas
- dataset_ml_trimestral.csv.gz (robustez trimestral): 4,292 ETF-trimestre en 22 trimestres (2021-03 a 2026-06), 3,888 con target

## 8. Tamaño muestral
- ETFs elegibles por mes: mín. 61 (2021-01), mediana 186, máx. 369 (2026-08)
    - 2021-01: 61 elegibles, 61 con target
    - 2022-01: 102 elegibles, 102 con target
    - 2023-01: 158 elegibles, 158 con target
    - 2024-01: 194 elegibles, 191 con target
    - 2025-01: 260 elegibles, 260 con target
    - 2026-01: 321 elegibles, 321 con target
    - 2026-08: 369 elegibles, 0 con target
- tabla1_descriptivos.csv: alphas, flows y volatilidad de flows en % mensual; TNA y value added en millones de USD; expense ratio, turnover, spread y premium/discount en %; age en meses; tenure en años
- revision_tutor.xlsx: percentiles de todas las variables y de las rentabilidades mensuales y diarias de los ETFs y del mercado, panel de 13,278 ETF-mes y 14,850 regresiones rolling con sus betas

## 9. Correlaciones (equivalente a la Fig. 1)
- Mayores correlaciones absolutas entre variables: |prem/disc| medio – volatilidad prem/disc 0.89; size beta t-stat – value beta t-stat 0.54; market beta t-stat – R² 0.51; manager tenure – convertido 0.49; expense ratio – market beta t-stat -0.37
- Correlación del target con los predictores: entre -0.04 y 0.04 (máxima en valor absoluto: profitab. beta t-stat, 0.04)

## 10. Controles
| Control | Valor |
| --- | --- |
| Regresiones válidas (ETF-mes) | 14,850 |
| Regresiones descartadas por matriz singular | 0 |
| Realized alpha mensuales válidos (ETF-mes) | 14,183 |
| Expense ratios anuales preconversión descartados | 0 |
| Turnovers anuales preconversión descartados | 0 |
| Expense ratios anuales = 0 pasados a faltante | 8 |
| Turnovers anuales = 0 pasados a faltante | 15 |
| Equity % preconversión eliminados (convertidos) | 0 |
| ETF-mes con DRI en el mes pero dados de baja antes del cierre (excluidos) | 113 |
| ETF-mes elegibles con expense ratio del folleto | 0 |
| ETF-mes elegibles sin expense ratio (missing -> 0) | 1,527 |