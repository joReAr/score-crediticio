# 🎯 Modelo de Credit Scoring: Predicción de Probabilidad de Incumplimiento

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![AUC](https://img.shields.io/badge/AUC-0.80-brightgreen?style=flat-square)](README.md)
[![KS](https://img.shields.io/badge/KS-0.51-brightgreen?style=flat-square)](README.md)

---

## 📊 Resumen Ejecutivo

Desarrollo de un modelo predictivo de riesgo crediticio que estima la probabilidad de incumplimiento de pago a 2 años. El modelo alcanza un **AUC de 0.80** y **KS de 0.51**, permitiendo reducir la tasa de morosidad en **68%** mediante estrategias de aprobación optimizadas.

### Impacto de Negocio

| Métrica | Valor | Impacto |
|---------|-------|---------|
| **Reducción Bad Rate** | 68% | Al rechazar el 50% más riesgoso |
| **Lift Primer Decil** | 5.0x | Top 10% concentra mayoría de defaults |
| **AUC-ROC** | 0.80 | Poder discriminatorio sólido |
| **KS Statistic** | 0.51 | Alta separación entre buenos y malos |

---

## 🎯 Objetivo del Proyecto

Construir un sistema de scoring crediticio que permita a instituciones financieras:

1. **Evaluar objetivamente** el riesgo de nuevos solicitantes de crédito
2. **Optimizar políticas** de aprobación basadas en evidencia cuantitativa
3. **Reducir pérdidas** mediante identificación temprana de clientes de alto riesgo
4. **Cumplir requisitos regulatorios** con modelos interpretables y auditables

---

## 📁 Dataset

- **Fuente**: Kaggle - Give Me Some Credit Competition
- **Registros**: 150,000 solicitantes de crédito
- **Variables**: 11 características financieras y demográficas
- **Target**: Incumplimiento grave en los últimos 2 años (6.7% de la muestra)
- **Período**: Datos históricos de comportamiento crediticio

---

## 🔍 Análisis Exploratorio: Hallazgos Clave

### Segmentación por Edad

<div align="center">
  <img src="images/age_distributions.png" alt="Distribuciones por Edad" width="100%"/>
  <p><i>Distribución de edad entre buenos pagadores (azul) y morosos (naranja). Los clientes morosos tienden a ser significativamente más jóvenes.</i></p>
</div>

**Insight Principal**: Existe una clara segmentación etaria en el comportamiento de pago:
- **Adultos mayores (65+)**: Tasa de default de 2.5%
- **Población activa (25-64)**: Tasa de default de 7.8%
- **Diferencia**: Los seniors tienen **3x menos probabilidad** de incumplir

Esta diferencia justifica estrategias de pricing y aprobación diferenciadas por segmento etario.

### Multicolinealidad en Variables de Morosidad

<div align="center">
  <img src="images/correlation_matrix.png" alt="Matriz de Correlación" width="90%"/>
  <p><i>Matriz de correlación de Pearson. Las variables de atrasos (30-59, 60-89, 90+ días) muestran correlaciones superiores a 0.98.</i></p>
</div>

**Implicación Metodológica**: La alta correlación entre variables de morosidad histórica (>0.98) indica que un cliente que tiene atrasos de un tipo tiende a tener atrasos de otros tipos. Esta redundancia se aborda mediante la creación de features agregadas en el proceso de ingeniería de variables.

---

## 🛠️ Metodología

### 1. Preprocesamiento de Datos

**Desafíos identificados**:
- Valores imposibles (negativos en variables positivas, outliers >100,000)
- Tipos de datos incorrectos (numéricas almacenadas como strings)
- Missing values (~20% en ingreso mensual y dependientes)

**Estrategia de limpieza**:
- Conversión de tipos de datos con validación
- Aplicación de valores absolutos para variables inherentemente positivas
- Creación de indicadores de missing values antes de imputar
- Imputación estratificada por grupo etario
- Winsorización de outliers extremos (percentil 99)

### 2. Feature Engineering

Transformación de variables de morosidad altamente correlacionadas en features de contexto:

```python
# De variables numéricas a indicadores binarios
late_payments_30_59 → Indicador de atrasos moderados
late_payments_60_89 → Indicador de atrasos severos
late_payments_90+ → Indicador de atrasos críticos
any_late_payment → Flag de cualquier historial de atraso
```

**Variables demográficas**:
- `is_senior`: Segmentación de adultos mayores (65+)
- `age_category`: Categorización en grupos de riesgo

### 3. Modelamiento

**Modelo seleccionado**: Regresión Logística con balance de clases

```python
LogisticRegression(
    class_weight='balanced',  # Compensa desbalance 93/7
    max_iter=1000,
    random_state=42
)
```

**Justificación técnica**:
- ✅ **Interpretabilidad**: Coeficientes tienen significado directo de negocio (Odds Ratios)
- ✅ **Cumplimiento regulatorio**: Explicable ante auditorías y reguladores (Basel III)
- ✅ **Calibración**: Las probabilidades predichas son probabilidades reales
- ✅ **Estabilidad**: Menor propensión al overfitting vs modelos complejos

---

## 📈 Resultados del Modelo

### Desempeño Predictivo

<div align="center">
  <img src="images/roc_curve.png" alt="Curvas ROC" width="100%"/>
  <p><i>Curvas ROC para conjuntos de entrenamiento y validación. AUC de 0.80 indica buen poder discriminatorio con estabilidad entre train/test (sin overfitting).</i></p>
</div>

| Métrica | Train | Validación | Interpretación |
|---------|-------|------------|----------------|
| **AUC-ROC** | 0.804 | 0.802 | Discriminación sólida y estable |
| **KS Statistic** | 0.510 | 0.506 | Alta separación entre clases |
| **Brier Score** | 0.053 | 0.053 | Excelente calibración probabilística |

El AUC de 0.80 posiciona al modelo en el rango de "bueno" para scoring crediticio, mientras que la similitud entre train y validación confirma la generalización adecuada.

### Análisis de Lift: Concentración de Riesgo

<div align="center">
  <img src="images/lift_chart.png" alt="Análisis de Lift" width="100%"/>
  <p><i>Lift por deciles de riesgo. El primer decil (10% más riesgoso) tiene un lift de 5.0x, capturando aproximadamente el 50% de todos los incumplimientos.</i></p>
</div>

**Interpretación de Negocio**:

El modelo demuestra excelente capacidad de segmentación:

| Decil | % Población | Defaults Capturados | Lift | Tasa Default |
|-------|-------------|---------------------|------|--------------|
| **1 (Más riesgo)** | 10% | 50% | 5.0x | 33.5% |
| **2** | 10% | 18% | 1.8x | 12.1% |
| **3** | 10% | 8% | 0.8x | 5.4% |
| **10 (Menor riesgo)** | 10% | 1% | 0.1x | 0.7% |

**Insight crítico**: La tasa de default en el decil más riesgoso (33.5%) es **48 veces mayor** que en el decil más seguro (0.7%), demostrando la efectividad del modelo para separar poblaciones.

### Estrategias de Aprobación Optimizadas

<div align="center">
  <img src="images/validation_curves.png" alt="Curvas de Validación" width="100%"/>
  <p><i>Análisis de trade-offs entre tasa de aprobación y métricas de riesgo. Muestra el impacto de diferentes umbrales de decisión en bad rate, bad capture y good reject.</i></p>
</div>

**Escenarios de Negocio**:

| Estrategia | Tasa Aprobación | Bad Rate | Defaults Evitados | Aplicación |
|------------|-----------------|----------|-------------------|------------|
| **Sin modelo** | 100% | 6.7% | 0% | Baseline actual |
| **Conservadora** | 50% | 2.1% | 68% | Productos alto riesgo |
| **Balanceada** | 75% | 4.3% | 35% | Productos estándar |
| **Agresiva** | 90% | 5.8% | 13% | Productos masivos |

**Recomendación estratégica**: Una política que apruebe el 50% menos riesgoso reduce la morosidad en **dos tercios** mientras mantiene volumen significativo de originación.

---

## 💡 Conclusiones

### Hallazgos Principales

1. **Efectividad del Modelo**
   - El modelo alcanza un AUC de 0.80 y KS de 0.51, métricas sólidas para scoring crediticio
   - Demuestra estabilidad entre entrenamiento y validación (no hay overfitting)
   - La calibración es excelente (Brier Score: 0.053)

2. **Concentración de Riesgo**
   - El 10% de mayor riesgo concentra el 50% de todos los incumplimientos
   - Esto permite estrategias de intervención focalizada altamente eficientes
   - El lift de 5.0x en el primer decil valida el poder discriminatorio

3. **Segmentación Demográfica**
   - Los adultos mayores (65+) presentan tasas de default 3x menores
   - Esta diferencia es estadísticamente significativa y persistente
   - Justifica políticas de aprobación y pricing diferenciadas

4. **Importancia del Historial de Morosidad**
   - Las variables de atrasos históricos son los predictores más fuertes
   - Un único atraso de 90+ días incrementa el riesgo en 69% (OR: 1.69)
   - Esto confirma que el comportamiento pasado es el mejor predictor del futuro

### Impacto Esperado

**Reducción de Pérdidas**:
- Implementar una estrategia de rechazo del 50% más riesgoso reduce la morosidad de 6.7% a 2.1%
- En una cartera de $100M, esto representa una reducción de pérdidas de $4.6M anuales

**Optimización de Capital**:
- Mejor segmentación permite asignación más eficiente de capital regulatorio
- Clientes de bajo riesgo requieren menos provisiones bajo Basel III

**Eficiencia Operativa**:
- Automatización de decisiones en el 90% de casos más claros
- Liberación de analistas para casos complejos de la zona gris

### Limitaciones y Próximos Pasos

**Limitaciones del modelo actual**:
- No considera variables macroeconómicas (ciclo económico, desempleo)
- Dataset estático sin capacidad de actualización dinámica
- Falta análisis de stress testing bajo escenarios adversos

**Recomendaciones para continuar**:
1. **Calibración avanzada**: Implementar Platt Scaling o Isotonic Regression
2. **Modelos ensemble**: Comparar con XGBoost y construir ensemble ponderado
3. **Interpretabilidad**: Desarrollar SHAP values para explicaciones individuales
4. **Monitoreo continuo**: Implementar tracking de model drift y recalibración automática
5. **MLOps**: Deploy en producción con pipeline CI/CD en AWS SageMaker

---

## 🏆 Valor del Proyecto

Este proyecto demuestra competencias clave en ciencia de datos aplicada a banca:

✅ **Análisis exploratorio profundo** con identificación de insights accionables  
✅ **Manejo riguroso de calidad de datos** en datasets reales con múltiples desafíos  
✅ **Feature engineering fundamentado** con justificación estadística y de negocio  
✅ **Selección de modelo apropiada** considerando interpretabilidad y regulación  
✅ **Evaluación completa** con métricas técnicas (AUC, KS) y de negocio (Lift, Bad Rate)  
✅ **Traducción de métricas técnicas a impacto financiero** cuantificable  

El modelo está listo para ser integrado en un flujo de decisión crediticia real, con la documentación y validación necesaria para cumplir con requisitos regulatorios.

---

## 📁 Estructura del Proyecto

```
credit-scoring-model/
│
├── README.md                      # Este archivo
├── score_crediticio.ipynb         # Notebook principal con todo el análisis
├── requirements.txt               # Dependencias del proyecto
│
├── data/
│   ├── cs-training.csv           # Dataset de entrenamiento (150k registros)
│   ├── cs-test.csv               # Dataset de prueba
│   └── Data Dictionary.xls       # Diccionario de variables
│
├── images/                        # Visualizaciones para README
│   ├── roc_curve.png             # Curvas ROC y métricas
│   ├── lift_chart.png            # Análisis de lift por deciles
│   └── feature_importance.png    # Importancia de variables
```

---

## 📚 Referencias y Recursos

### Conceptos Clave
- **AUC-ROC**: Mide la capacidad del modelo para discriminar entre clases
- **KS Statistic**: Máxima separación entre distribuciones de buenos y malos
- **Lift**: Mejora en detección vs selección aleatoria
- **Brier Score**: Medida de calibración probabilística

---

**Jose Antonio Enmanuel Reyes Arcos** - *Jr. Data Scientist & Jr. ML Engineer*

Especializado en modelamiento de riesgo crediticio, machine learning aplicado a banca y MLOps.

- LinkedIn: www.linkedin.com/in/josereyes98
- Email: j.reyes.arcos98@gmail.com
