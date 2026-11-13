# Informe de limpieza de la muestra (versión 5)

## 1. Lectura e identificación
- ETFs leídos: **1057**; filas defectuosas saltadas y registradas: 0
- ETFs sin ISIN: 0 ()
- ISIN repetidos: se conserva el registro con más datos; eliminados 1 (Clockwise Core Equity & Innovt ETF {mg})
- Nombres repetidos con ISIN distinto (ETFs distintos): Columbia Large Cap Growth ETF, Nuveen Dividend Growth ETF

## 2. Series diarias: periodo y calendario
- Observaciones diarias anteriores a 2020-01-01 eliminadas: 0 (primera fecha del fichero: 2020-01-01)
- Calendario oficial de Ken French (CRSP) hasta 2026-08-31; después, detección por datos. Control de la detección: encuentra 64 de los 65 festivos oficiales y marca 0 días hábiles por error.
- Días naturales: 2465; fines de semana eliminados: 704; festivos eliminados: 66; **días hábiles: 1695** (2020-01-02 a 2026-09-30)

## 3. Valores imposibles o no válidos puestos a missing (antes de calcular la fecha de cotización)
- spread ≤ 0 % (no válido: Morningstar no tiene la horquilla de ese día): 703
    comprobación: 700 de los 703 ceros caen en días con premium/discount (el ETF ya cotizaba); 213 ETFs tienen algún spread 0 y en 187 de ellos todos los ceros son anteriores a su primer spread positivo (primeras semanas tras el lanzamiento)
- spread ≥ 200 %: 126
- premium/discount ≤ -100 %: 0
- TNA ≤ 0: 10
- shares outstanding ≤ 0: 0
- DRI ≤ 0: 0
- DMRI ≤ 0: 0
- Observaciones posteriores a la fecha de baja (liquidación/fusión) eliminadas: 8483
- Correcciones caso a caso decididas en la tutoría: 2 datos a faltante (detalle en correcciones_aplicadas.csv)

## 4. Fecha real de cotización y ETFs convertidos desde mutual funds
- Convertidos (cotizan > 90 días después del inicio de su DRI): **90**
- Convertidos: observaciones anteriores a la conversión eliminadas: 277061 (DRI y TNA guardados en historico_preconversion.csv.gz)
- No convertidos: observaciones previas al primer dato de mercado eliminadas: 3930 (747 ETFs con DRI antes de su primer spread o premium/discount)
- primer_dato_dri recalculado tras los cortes: cambia en 837 ETFs (se conserva la fecha original en primer_dato_dri_original)
- ETFs con DRI pero sin ningún spread ni premium/discount (cotización no verificable): 3 (Calamos Timpani Active SMID Growth ETF, Global X LLM ETF, Westwood Salient Enh Pwr & Infras ETF)

## 5. Valores extremos (posibles): se conservan y se listan para revisión
- spread > 10 %: 1830
- |premium/discount| > 20 %: 549
- |rentabilidad diaria DRI| > 25%: 41

## 6. Exclusiones por tipo de vehículo o estrategia (marcadas, no borradas)
- duplicado: 1 ETFs
- clasificado_como_pasivo: 0 ETFs
- estructura_legal_no_ETF: 2 ETFs
- vehiculo_no_ETF_estandar: 9 ETFs (8 no excluidos ya por un motivo anterior)
- apalancado_o_inverso: 10 ETFs
- accion_individual_ADRhedged: 12 ETFs
- opciones_o_cobertura: 34 ETFs (33 no excluidos ya por un motivo anterior)
- BDC: 2 ETFs
- no_renta_variable: 1 ETFs
- derivados_sobre_cartera: 9 ETFs
- cannabis_o_psicodelicos: 11 ETFs (10 no excluidos ya por un motivo anterior)
- categoria_no_RV_EEUU: 13 ETFs (10 no excluidos ya por un motivo anterior)
- categoria_activos_digitales: 10 ETFs (9 no excluidos ya por un motivo anterior)
- corto_o_apalancado_dominante: 0 ETFs
    (comprobación: más del 80% de sus meses con Equity % Short > 50 % o Long > 150 %; los cortos y apalancados se identifican por el nombre)
- sin_datos_diarios_desde_2020: 63 ETFs (38 no excluidos ya por un motivo anterior)
- sin_fecha_cotizacion_verificable: 3 ETFs (2 no excluidos ya por un motivo anterior)
- Comprobación de gestión activa (Active/Passive Strategy Type): Active-Discretionary 589, Active-Systematic 218, (vacío) 207, Active-Other 42. Ningún ETF clasificado como pasivo; los vacíos proceden del filtro 'Actively Managed = Yes' de la descarga.
- **ETFs en el universo principal: 909** (liquidados o fusionados: 165)
- Categorías Morningstar: 26 (detalle en categorias_morningstar.csv)
- Comprobación de cortos y apalancamiento: 13 ETFs tienen algún mes con Short > 50 % o Long > 150 %; 0 lo cumplen en más del 80% de sus meses (máximo: 58%). Detalle en comprobacion_cortos_apalancamiento.csv

## 7. Ficheros generados
- panel_diario.csv.gz: 631,229 filas (ETF × día hábil)
- panel_mensual.csv.gz: 29,066 filas (Equity % Long, Short y Net mensuales desde la cotización como ETF; # of Stock Holdings no se usa)
- categorias_morningstar.csv, comprobacion_cortos_apalancamiento.csv, correcciones_aplicadas.csv
- panel_anual.csv: 2,060 filas (expense ratio y turnover 2019–2025; se usarán con 1 año de retraso)
- historico_preconversion.csv.gz, revisar_valores_extremos.csv, etf_estaticos.csv

## 8. Variable descartada: volumen negociado (Daily Volume Value)
- ETFs con DRI y sin ningún dato de volumen: activos 3 de 808; liquidados/fusionados 81 de 185.
- Volumen disponible en el mes: P(baja en los 12 meses siguientes) = 4.4% (n = 20,444 ETF-mes)
- Volumen AUSENTE en el mes: P(baja en los 12 meses siguientes) = 51.6% (n = 1,734 ETF-mes)
- Conclusión: la disponibilidad del volumen depende de la desaparición futura del ETF; se excluye.

## 9. Controles de calidad
| Control | Valor |
| --- | --- |
| Filas defectuosas en el CSV | 0 |
| ETFs sin ISIN (identificados por ticker o nº de fila) | 0 |
| Observaciones diarias anteriores a 2020 eliminadas | 0 |
| Festivos eliminados | 66 |
| Imposibles o no válidos a missing: spread ≤ 0 % (no válido: Morningstar no tiene la horquilla de ese día) | 703 |
|    spreads 0 en días con premium/discount (el ETF ya cotizaba) | 700 |
|    ETFs con spread 0 / con todos los ceros antes del primer spread positivo | 213 / 187 |
| Imposibles o no válidos a missing: spread ≥ 200 % | 126 |
| Imposibles o no válidos a missing: premium/discount ≤ -100 % | 0 |
| Imposibles o no válidos a missing: TNA ≤ 0 | 10 |
| Imposibles o no válidos a missing: shares outstanding ≤ 0 | 0 |
| Imposibles o no válidos a missing: DRI ≤ 0 | 0 |
| Imposibles o no válidos a missing: DMRI ≤ 0 | 0 |
| Observaciones posteriores a la fecha de baja eliminadas (valores rellenados) | 8,483 |
| Correcciones caso a caso (tutoría): datos puestos a faltante | 2 |
| ETFs convertidos desde mutual funds | 90 |
| Observaciones del mutual fund previo a la conversión eliminadas | 277,061 |
| No convertidos: observaciones previas al primer dato de mercado eliminadas | 3,930 |
|    ETFs no convertidos afectados (DRI) | 747 |
| ETFs cuyo primer dato utilizable cambia tras los cortes | 837 |
| ETFs con DRI pero sin fecha de cotización verificable | 3 |
| Extremos marcados: spread > 10 % | 1,830 |
| Extremos marcados: |premium/discount| > 20 % | 549 |
| Extremos marcados: |rentabilidad DRI| > 25% | 41 |
| Equity % (Long) anterior a la cotización como ETF eliminado: convertidos (mutual fund) | 3,270 |
| Equity % (Long) anterior a la cotización como ETF eliminado: resto | 397 |
| Excluidos: duplicado | 1 |
| Excluidos: clasificado_como_pasivo | 0 |
| Excluidos: estructura_legal_no_ETF | 2 |
| Excluidos: vehiculo_no_ETF_estandar | 8 |
| Excluidos: apalancado_o_inverso | 10 |
| Excluidos: accion_individual_ADRhedged | 12 |
| Excluidos: opciones_o_cobertura | 33 |
| Excluidos: BDC | 2 |
| Excluidos: no_renta_variable | 1 |
| Excluidos: derivados_sobre_cartera | 9 |
| Excluidos: cannabis_o_psicodelicos | 10 |
| Excluidos: categoria_no_RV_EEUU | 10 |
| Excluidos: categoria_activos_digitales | 9 |
| Excluidos: corto_o_apalancado_dominante | 0 |
| Excluidos: sin_datos_diarios_desde_2020 | 38 |
| Excluidos: sin_fecha_cotizacion_verificable | 2 |
| ETFs en el universo principal | 909 |
|    de ellos liquidados o fusionados | 165 |
| ETFs con algún mes con Short > 50 % o Long > 150 % (comprobación) | 13 |
|    de ellos con más del 80% de sus meses (se excluyen) | 0 |
| expense_ratio < 0 puestos a missing | 0 |
| expense_ratio del año de conversión o anteriores eliminados (convertidos) | 404 |
| turnover < 0 puestos a missing | 0 |
| turnover del año de conversión o anteriores eliminados (convertidos) | 497 |

| Variable diaria | Obs. tras calendario | Obs. finales |
| --- | --- | --- |
| dri | 736,480 | 629,542 |
| dmri | 724,920 | 629,671 |
| tna | 669,376 | 623,270 |
| shares_out | 664,333 | 623,211 |
| spread | 589,565 | 588,673 |
| prem_disc | 627,419 | 627,411 |