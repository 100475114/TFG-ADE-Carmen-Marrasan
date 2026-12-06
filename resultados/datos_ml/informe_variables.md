# Informe de construcción del target y los predictores

## 1. Factores y calendario
- Factores FF5 + Momentum diarios de Ken French (en %, pasados a decimal): 2020-01-02 a 2026-08-31 (1674 días). Los datos de los ETFs posteriores a la última fecha de factores no se usan.
- Días del panel sin factores (posteriores a 2026-08-31): 21
- Rentabilidades diarias en exceso (DRI): 553,667 observaciones válidas

## 2. Regresión FF5+MOM rolling (12 meses diarios, mínimo 210 días)
- Regresiones válidas (ETF × mes con ≥ 210 días): 19,296

## 3. Realized alpha mensual (betas de la ventana que termina en m-1, agregación: suma)
- Agregación de los alphas diarios: suma (código del paper: suma). Comparación con la alternativa: correlación 0.9918, diferencia media absoluta 3.12 pb
- ETF-mes con realized alpha (≥ 83% de días válidos en el mes): 18,422

## 4. Características mensuales
- Flows (fórmula del paper, winsorizados P1–P99 cada mes): 24,088 ETF-mes; volatilidad de flows (12 meses, mín. 10): 18,055
- Expense ratio y turnover anuales iguales a 0 pasados a dato faltante (tutoría): 17 y 29 datos anuales; si hay una memoria anterior, se usa esa
- Expense ratio y turnover: la memoria anual del año A se usa desde abril de A+1, cuando ya es pública (Rule 30e-1: envío a los partícipes en 60 días; Form N-CSR: registro en la SEC en 10 días más). Comprobado que ningún mes usa una memoria posterior. Supuesto: Morningstar fecha cada dato anual con el año en que cierra el ejercicio
- Manager tenure reconstruido desde Manager History: 31,789 ETF-mes
- Bloque ETF: spread, |premium/discount| y volatilidad del premium/discount winsorizados cada mes al 1% y al 99% (como los flows)
- Equity %: último dato disponible, válido como máximo 12 meses; sin datos anteriores a la cotización como ETF

## 5. Universo elegible en cada mes (filtros dinámicos)
- Meses desde 2021-01 (primer mes en que se pueden calcular las 17 características)
- tras 'vivo al cierre del mes': 25,460
- tras 'edad ≥ 12 meses': 17,871
- tras 'TNA ≥ 5 M USD alcanzado': 17,185
- tras 'Equity % > 70': 17,042
- tras 'regresión válida (≥ 210 días)': 17,042
- Fuente del expense ratio en los ETF-mes elegibles: última memoria anual publicada 15,001, missing 1,973, penúltima memoria anual publicada 68

## 6. Panel final
- Filas (ETF-mes elegibles): 17,042; meses: 2021-01 a 2026-08; con target: 16,513
- ETFs distintos en el panel (elegibles al menos un mes): 578; con al menos un mes con target: 569

## 7. Estandarización cross-sectional y missing = 0 (como el paper)
- % de missing por característica antes de imputar: turnover 11.7%, value added 11.7%, expense ratio 11.6%, volatilidad flows 2.7%, spread medio 0.2%, flows 0.1%, TNA 0.1%
- dataset_ml.csv.gz en el formato de scaled_annual_data_JFE del paper: Date = mes del target, 'realized alpha' = target, resto = características del mes anterior estandarizadas
- dataset_ml_trimestral.csv.gz (robustez trimestral): 5,510 ETF-trimestre en 22 trimestres (2021-03 a 2026-06), 4,990 con target

## 8. Tamaño muestral
- ETFs elegibles por mes: mín. 80 (2021-01), mediana 239, máx. 468 (2026-08)
    - 2021-01: 80 elegibles, 80 con target
    - 2022-01: 130 elegibles, 130 con target
    - 2023-01: 198 elegibles, 198 con target
    - 2024-01: 252 elegibles, 249 con target
    - 2025-01: 336 elegibles, 336 con target
    - 2026-01: 403 elegibles, 402 con target
    - 2026-08: 468 elegibles, 0 con target
- tabla1_descriptivos.csv: alphas, flows y volatilidad de flows en % mensual; TNA y value added en millones de USD; expense ratio, turnover, spread y premium/discount en %; age en meses; tenure en años
- revision_tutor.xlsx: percentiles de todas las variables y de las rentabilidades mensuales y diarias de los ETFs y del mercado, panel de 17,042 ETF-mes y 19,296 regresiones rolling con sus betas

## 9. Correlaciones (equivalente a la Fig. 1)
- Mayores correlaciones absolutas entre variables: |prem/disc| medio – volatilidad prem/disc 0.86; size beta t-stat – value beta t-stat 0.51; market beta t-stat – R² 0.48; manager tenure – convertido 0.45; age – manager tenure 0.42
- Correlación del target con los predictores: entre -0.03 y 0.09 (máxima en valor absoluto: realized alpha, 0.09)

## 10. Controles
| Control | Valor |
| --- | --- |
| Regresiones válidas (ETF-mes) | 19,296 |
| Regresiones descartadas por matriz singular | 0 |
| Realized alpha mensuales válidos (ETF-mes) | 18,422 |
| Expense ratios anuales preconversión descartados | 0 |
| Turnovers anuales preconversión descartados | 0 |
| Expense ratios anuales = 0 pasados a faltante | 17 |
| Turnovers anuales = 0 pasados a faltante | 29 |
| Equity % preconversión eliminados (convertidos) | 0 |
| ETF-mes con DRI en el mes pero dados de baja antes del cierre (excluidos) | 155 |
| ETF-mes elegibles con expense ratio del folleto | 0 |
| ETF-mes elegibles sin expense ratio (missing -> 0) | 1,973 |
| ETFs elegibles al menos un mes | 578 |
| ETFs con al menos un mes con target | 569 |