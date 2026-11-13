# Diagnóstico de precios poco actualizados y betas de Dimson

- 909 ETFs, 1674 días (2020-01-02 a 2026-08-31)

## 1. Ventanas de 12 meses del panel del machine learning (ETF-mes)
- ETF-mes con regresión de Dimson: 17,042
- Beta del mercado del día anterior: media 0.013, mediana 0.005
- Significativa al 5 %: positiva en el 8.8% de los ETF-mes y negativa en el 3.7% (por azar, ~2,5 % cada una)
- Beta del mercado media: 0.938 con la regresión del TFG y 0.950 con Dimson (mismo día + día anterior)
- smb del día anterior: |t| > 1,96 en el 7.5% de los ETF-mes
- hml del día anterior: |t| > 1,96 en el 5.2% de los ETF-mes
- rmw del día anterior: |t| > 1,96 en el 8.4% de los ETF-mes
- cma del día anterior: |t| > 1,96 en el 7.4% de los ETF-mes
- mom del día anterior: |t| > 1,96 en el 7.2% de los ETF-mes

## 2. Por ETF, con toda su historia (≥ 250 días; errores de White)
- ETFs: 615
- Beta del mercado del día anterior significativa al 5 %: positiva en el 10.9% y negativa en el 2.4%
- Mediana de la beta del día anterior: 0.006 (mediana de la del mismo día: 0.956)
- En los ETFs con beta retardada significativa y positiva, mediana de la beta del día anterior: 0.087

## 3. Realized alpha y target con las betas de Dimson
- Control: realized alpha recalculado frente al del script 2: correlación 1.000000, diferencia máxima 4.92e-07
- Realized alpha (mes t): 17,042 ETF-mes; correlación TFG-Dimson 0.984; correlación de rangos media por mes 0.977; media -0.117 % frente a -0.109 %; desviación 2.43 % frente a 2.44 %; diferencia absoluta media 0.273 puntos
- Target (mes t+1): 16,513 ETF-mes; correlación TFG-Dimson 0.984; correlación de rangos media por mes 0.977; media -0.120 % frente a -0.110 %; desviación 2.41 % frente a 2.42 %; diferencia absoluta media 0.270 puntos

## 4. Persistencia del realized alpha de un mes al siguiente (panel del machine learning)
- Betas TFG, todos los meses (67 meses): correlación de rangos media 0.037 (t 1.66; positiva el 58 % de los meses); alpha de t+1 del 10 % superior menos el resto 0.281 % (t 1.31)
- Betas TFG, meses fuera de muestra (2023-01 a 2026-07) (43 meses): correlación de rangos media 0.060 (t 2.31; positiva el 58 % de los meses); alpha de t+1 del 10 % superior menos el resto 0.489 % (t 2.03)
- Betas Dimson, todos los meses (67 meses): correlación de rangos media 0.035 (t 1.69; positiva el 57 % de los meses); alpha de t+1 del 10 % superior menos el resto 0.321 % (t 1.74)
- Betas Dimson, meses fuera de muestra (2023-01 a 2026-07) (43 meses): correlación de rangos media 0.053 (t 2.02; positiva el 58 % de los meses); alpha de t+1 del 10 % superior menos el resto 0.466 % (t 1.99)

## 5. Cartera del 10 % con mayor realized alpha: valor liquidativo (DRI) frente a precio de bolsa (DMRI)
- DRI (valor liquidativo): FF3+MOM 0.186 (0.251; 43 meses); FF5 0.396** (0.190; 43 meses); FF5+MOM 0.407** (0.189; 43 meses); FF5+MOM+LIQ 0.199 (0.247; 35 meses)
- DMRI (precio de bolsa): FF3+MOM 0.230 (0.263; 43 meses); FF5 0.439** (0.192; 43 meses); FF5+MOM 0.452** (0.191; 43 meses); FF5+MOM+LIQ 0.238 (0.242; 35 meses)
- DMRI menos medio spread por compraventa: FF3+MOM 0.024 (0.272; 43 meses); FF5 0.236 (0.207; 43 meses); FF5+MOM 0.241 (0.209; 43 meses); FF5+MOM+LIQ 0.070 (0.247; 35 meses)

Alpha mensual en %, error estándar de Newey-West (12 retardos) entre paréntesis. * p<0,10; ** p<0,05; *** p<0,01.