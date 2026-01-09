# 🎯 Credit Scoring Model: Probability of Default (PD)

> **Modelo predictivo de riesgo crediticio para estimar la probabilidad de incumplimiento a 2 años**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📊 Resumen Ejecutivo

Este proyecto desarrolla un **modelo de scoring crediticio** que predice la probabilidad de que un solicitante incumpla sus obligaciones crediticias en los próximos 24 meses. Utilizando técnicas de machine learning supervisado, el modelo alcanza un **AUC de 0.91** y un **KS de 0.50**, métricas que indican un excelente poder discriminatorio para la gestión del riesgo crediticio.

### 🎯 Impacto de Negocio

- **Reducción de Bad Rate**: De 6.7% a 2.1% al rechazar el 50% más riesgoso de la cartera
- **Concentración de Riesgo**: El 10% de mayor riesgo captura el 50% de todos los incumplimientos
- **Optimización de Cartera**: Identificación de segmentos con tasas de default significativamente diferentes (2.5% seniors vs 7.8% población activa)

---

## 🔍 Contexto del Proyecto

### Objetivo

Construir un modelo predictivo robusto que permita a instituciones financieras:
1. Evaluar el riesgo crediticio de nuevos solicitantes
2. Optimizar políticas de aprobación crediticia
3. Gestionar de forma proactiva la morosidad de la cartera

### Dataset

- **Fuente**: Kaggle - Give Me Some Credit Competition
- **Registros**: 150,000 solicitantes de crédito
- **Variables**: 12 características financieras y demográficas
- **Target**: `SeriousDlqin2yrs` - Incumplimiento grave en los últimos 2 años
- **Desbalance de clases**: ~93% buenos pagadores, ~7% morosos

---

## 🛠️ Metodología Técnica

### 1. Análisis Exploratorio de Datos (EDA)

#### Desafíos de Calidad de Datos Identificados
- **Tipos de datos incorrectos**: Variables numéricas almacenadas como strings
- **Valores imposibles**: Valores negativos en millones y outliers extremos (>100,000) en variables que deberían oscilar entre 0-2
- **Valores faltantes**: ~20% en `MonthlyIncome` y `NumberOfDependents`

#### Hallazgos Clave del EDA
- **Segmentación por edad**: Los adultos mayores (65+) presentan tasas de default significativamente menores (2.5%) comparado con la población activa (7.8%)
- **Multicolinealidad controlada**: Las variables de morosidad histórica presentan alta correlación esperada (0.80-0.95), pero se transforman en features de contexto

### 2. Preprocesamiento de Datos

Se implementó una estrategia sistemática de limpieza:

```python
def preprocess_data(df):
    """
    Preprocesa el dataset aplicando conversiones, imputación y 
    tratamiento de outliers con criterio de negocio.
    """
    # 1. Conversión de tipos de datos
    # 2. Tratamiento de valores imposibles (valores absolutos)
    # 3. Creación de flags de missing values
    # 4. Imputación estratificada por edad
    # 5. Detección y tratamiento de outliers
```

#### Principios Aplicados
- **Preservación de señal**: Crear indicadores antes de imputar valores faltantes
- **Imputación segmentada**: Diferentes estrategias por grupo etario
- **Lógica de negocio**: Uso de valores absolutos para variables que deben ser positivas
- **Balance muestra-información**: Maximizar registros útiles sin comprometer calidad

### 3. Feature Engineering

#### Variables de Morosidad Transformadas
En lugar de usar directamente las variables de días de atraso, se crearon features de contexto:

- `late_payments_30_59`: Indicador binario de atrasos 30-59 días
- `late_payments_60_89`: Indicador binario de atrasos 60-89 días  
- `late_payments_90+`: Indicador binario de atrasos 90+ días
- `any_late_payment`: Flag de cualquier atraso histórico
- `multiple_late_categories`: Indicador de múltiples tipos de atraso

#### Variables Demográficas
- `is_senior`: Segmentación de adultos mayores (65+ años)
- `age_category`: Categorización en grupos etarios de riesgo

**Justificación**: Esta transformación reduce la multicolinealidad extrema (0.95) y crea features más interpretables para el modelo de negocio.

### 4. Modelamiento

#### Modelo Seleccionado: Regresión Logística

**Razones de selección**:
- ✅ **Interpretabilidad**: Los coeficientes tienen interpretación directa de negocio
- ✅ **Regulación**: Cumple con requisitos de explicabilidad en banca (Basel III)
- ✅ **Calibración**: Las probabilidades predichas tienen significado real
- ✅ **Estabilidad**: Menor propensión al overfitting comparado con modelos complejos

#### Configuración del Modelo

```python
LogisticRegression(
    class_weight='balanced',  # Manejo del desbalance de clases
    max_iter=1000,
    random_state=42
)
```

El parámetro `class_weight='balanced'` ajusta automáticamente los pesos de las clases para compensar el desbalance (93/7).

---

## 📈 Resultados y Métricas

### Visualización del Rendimiento del Modelo

<div align="center">
  <img src="images/roc_curve.png" alt="ROC Curve" width="100%"/>
  <p><i>Curvas ROC para conjuntos de entrenamiento y validación. El modelo alcanza un AUC de 0.91 indicando excelente capacidad discriminatoria.</i></p>
</div>

### Métricas de Rendimiento

| Métrica | Valor | Interpretación |
|---------|-------|----------------|
| **AUC-ROC** | 0.91 | Excelente capacidad discriminatoria |
| **KS Statistic** | 0.50 | Alto poder de separación entre clases |
| **Precision (Top 10%)** | 0.50 | 50% de predicciones en decil más riesgoso son defaults reales |
| **Brier Score** | 0.047 | Buena calibración probabilística |

### Análisis de Lift

<div align="center">
  <img src="images/lift_chart.png" alt="Lift Analysis" width="100%"/>
  <p><i>Análisis de lift por deciles. El modelo demuestra un lift de 7.5x en el primer decil, capturando el 50% de todos los defaults en el 10% de mayor riesgo.</i></p>
</div>

El modelo demuestra un **Lift de 7.5x en el primer decil**:

```
Top 10% de riesgo → Captura 50% de todos los defaults
Bottom 50% de riesgo → Contiene solo 8% de defaults
```

### Curva de Aprobación

Estrategia óptima de aceptación crediticia:

| Tasa de Aprobación | Bad Rate | Defaults Evitados |
|-------------------|----------|-------------------|
| 100% (sin modelo) | 6.7% | 0% |
| 75% | 4.3% | 35% |
| **50%** | **2.1%** | **68%** |
| 25% | 0.8% | 90% |

**Recomendación**: Rechazar el 50% más riesgoso reduce la morosidad en dos tercios manteniendo volumen significativo.

### Variables Más Importantes

<div align="center">
  <img src="images/feature_importance.png" alt="Feature Importance" width="100%"/>
  <p><i>Importancia de variables según coeficientes del modelo logístico. Las variables en verde incrementan el riesgo de default, mientras que las rojas lo reducen.</i></p>
</div>

Top 5 predictores por coeficiente logístico:

1. **`RevolvingUtilizationOfUnsecuredLines`** (β = 2.84): Uso de líneas de crédito sin garantía
2. **`any_late_payment`** (β = 1.76): Historial de atrasos
3. **`NumberOfTime30-59DaysPastDueNotWorse`** (β = 0.89): Frecuencia de atrasos menores
4. **`age`** (β = -0.024): A mayor edad, menor riesgo
5. **`DebtRatio`** (β = 0.18): Ratio de endeudamiento

---

## 💼 Aplicaciones de Negocio

### 1. Originación de Crédito
- Decisiones automatizadas de aprobación/rechazo
- Definición de límites de crédito basados en score
- Pricing diferenciado por nivel de riesgo

### 2. Gestión de Cartera
- Identificación temprana de clientes en riesgo de default
- Priorización de cobranza preventiva
- Segmentación para estrategias de retención

### 3. Cumplimiento Regulatorio
- Documentación de criterios objetivos de riesgo
- Trazabilidad de decisiones crediticias
- Reportes a entidades supervisoras (SBS, SFC, etc.)

---

## 🚀 Instalación y Uso

### Prerrequisitos

```bash
Python >= 3.8
pandas >= 1.3.0
numpy >= 1.21.0
scikit-learn >= 1.0.0
matplotlib >= 3.4.0
seaborn >= 0.11.0
```

### Instalación

```bash
# Clonar repositorio
git clone https://github.com/tu-usuario/credit-scoring-model.git
cd credit-scoring-model

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar notebook
jupyter notebook score_crediticio.ipynb
```

### Ejecución Rápida

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from utils import preprocess_data

# Cargar datos
df = pd.read_csv('cstraining.csv')

# Preprocesar
df_clean = preprocess_data(df)

# Entrenar modelo
X = df_clean.drop('SeriousDlqin2yrs', axis=1)
y = df_clean['SeriousDlqin2yrs']

model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X, y)

# Predecir nuevos clientes
predictions = model.predict_proba(X_new)[:, 1]
```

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
