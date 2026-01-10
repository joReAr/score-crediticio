# 📊 Segmentación de Clientes con RFM + Clustering (K-Means) — Online Retail

> **Objetivo**: transformar datos transaccionales en una **segmentación clara y accionable** que ayude a priorizar estrategias de retención, fidelización y reactivación (enfoque tipo “cartera”: identificar clientes de alto valor vs clientes en riesgo).

---

## 🎯 Objetivos del proyecto

1. **Entender el comportamiento de compra**: actividad en el tiempo, base activa y recurrencia.
2. **Construir una segmentación RFM** (Recency, Frequency, Monetary) para identificar perfiles de valor.
3. **Validar la segmentación** con un enfoque de *Machine Learning no supervisado* (K-Means).

---

## 🧭 Storytelling del análisis (visión de negocio)

Este análisis parte de una pregunta sencilla: **¿quiénes son mis mejores clientes y cuáles están en riesgo de perderse?**  
Para responderla, primero se observó la actividad global del negocio, luego el comportamiento de clientes (activos, nuevos y recurrentes), y finalmente se consolidó todo en un modelo RFM. Como capa adicional, se aplicó clustering para confirmar si los datos separan naturalmente a los clientes por valor.

---

## 1) 📈 Actividad del negocio en el tiempo (facturas por mes)

<div align="center">
  <img src="images/factura_mes.png" alt="Actividad temporal: facturas por mes" width="90%">
  <p><i>La actividad no es uniforme: se observan picos claros que ayudan a contextualizar la segmentación.</i></p>
</div>

**Lectura clave**: existe un **pico de actividad** hacia el final del periodo. Este patrón temporal ayuda a entender por qué ciertos clientes aparecen más activos (recientes) y otros no.

---

## 2) 👥 ¿El crecimiento viene por más clientes o por más compras?

<div align="center">
  <img src="images/transaccion_clientes.png" alt="Clientes activos vs frecuencia promedio" width="90%">
  <p><i>Comparación entre clientes activos y transacciones promedio por cliente: útil para entender el motor del crecimiento.</i></p>
</div>

**Hallazgo**: el comportamiento sugiere que el incremento de actividad se explica principalmente por **más clientes activos** (base más amplia), no únicamente por una mayor frecuencia individual.  
En términos de “gestión de cartera”, esto indica que **mantener activos a los clientes** es clave para sostener el desempeño.

---

## 3) 🌍 Distribución por países (para entender concentración)

<div align="center">
  <img src="images/distribucion_paises.png" alt="Distribución por países (sin UK)" width="90%">
  <p><i>Distribución de transacciones por país (sin UK) para observar mercados secundarios y evitar sesgo de escala.</i></p>
</div>

**Lectura clave**: fuera del mercado principal, existen países con actividad relevante. Esto ayuda a contextualizar segmentos y posibles estrategias (campañas o retención por mercado).

---

## 4) 🔁 Base de clientes: nuevos vs recurrentes

<div align="center">
  <img src="images/distrubicion_nuevos_vs_recurrentes.png" alt="Clientes nuevos vs recurrentes por mes" width="90%">
  <p><i>La recurrencia aporta estabilidad: el negocio se sostiene principalmente por clientes recurrentes.</i></p>
</div>

**Hallazgo**: la base muestra una presencia importante de **clientes recurrentes**, lo cual refuerza la utilidad del RFM:  
- **Recency** ayuda a detectar riesgo de inactividad  
- **Frequency y Monetary** ayudan a identificar valor y prioridad

---

## 5) 🧠 Segmentación RFM (reciente + frecuente + valioso)

El modelo RFM resume el comportamiento del cliente con tres métricas:

- **Recency**: días desde la última compra (más bajo = más reciente)
- **Frequency**: número de facturas únicas (más alto = más recurrente)
- **Monetary**: gasto acumulado (más alto = más valioso)

### 📌 Ejemplo de clientes con métricas RFM

| CustomerID | Recency | Frequency | Monetary |
|-----------:|--------:|----------:|---------:|
| 15826.0 | 56 | 3 | 1654.31 |
| 12516.0 | 78 | 2 | 1312.06 |
| 13571.0 | 13 | 12 | 2092.32 |
| 16672.0 | 2 | 20 | 8134.94 |
| 12707.0 | 292 | 1 | 603.42 |

**Lectura**: en una sola tabla ya se distinguen perfiles:
- clientes **muy recientes y recurrentes** (ej. CustomerID 16672.0)
- clientes **antiguos e infrecuentes** (ej. CustomerID 12707.0)

---

## 6) 🤖 Validación con clustering (K-Means)

Para confirmar si la separación por valor es “natural”, se aplicó **K-Means** sobre RFM transformado (log/escala).  
El resultado refuerza el hallazgo central: los datos separan claramente un grupo de **alto valor** del resto.

<div align="center">
  <img src="images/segmentacion_k_2.png" alt="Clusters: Recency vs Monetary (log scale), k=2" width="90%">
  <p><i>Separación clara entre clientes de alto valor (recientes y con mayor gasto) versus el resto.</i></p>
</div>

---

## 🔗 Relación entre variables (correlación en datos log)

Esta matriz ayuda a entender la estructura interna del comportamiento:

|                | Recency | Frequency | Monetary | Puntuacion_RFM |
|----------------|--------:|----------:|---------:|---------------:|
| **Recency** | 1.00 | -0.57 | -0.49 | -0.76 |
| **Frequency** | -0.57 | 1.00 | 0.81 | 0.80 |
| **Monetary** | -0.49 | 0.81 | 1.00 | 0.81 |
| **Puntuacion_RFM** | -0.76 | 0.80 | 0.81 | 1.00 |

**Interpretación simple**:
- A menor **Recency**, tiende a aumentar **Frequency** y **Monetary** (clientes recientes compran más y generan más valor).
- **Frequency** y **Monetary** están fuertemente relacionados: clientes que compran más veces suelen gastar más.
- La **Puntuación RFM** se alinea con los factores que explican “valor y actividad”.

---

## ✅ Conclusiones (impacto y valor del resultado)

- La segmentación RFM permitió identificar con claridad clientes **recientes, recurrentes y de alto valor**, frente a clientes con baja actividad o en riesgo de inactividad.
- K-Means confirmó la estructura: el dataset separa naturalmente un grupo de clientes estratégicos del resto de la base.
- El resultado es útil para decisiones como:
  - **Fidelización**: priorizar el grupo de alto valor
  - **Retención**: prevenir pérdida de clientes que empiezan a volverse “menos recientes”
  - **Reactivación**: campañas dirigidas a clientes con alta recency y bajo gasto

---

## 🧩 Funciones / lógica usada en el trabajo (extracto)

> Fragmentos representativos de la lógica aplicada (versión resumida):

```python
# 1) Métricas RFM por cliente
rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalAmount", "sum"),
)

# 2) Scoring por cuantiles (R invertida)
rfm["R"] = pd.qcut(rfm["Recency"], 5, labels=[5,4,3,2,1])
rfm["F"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1,2,3,4,5])
rfm["M"] = pd.qcut(rfm["Monetary"], 5, labels=[1,2,3,4,5])

rfm["Puntuacion_RFM"] = rfm[["R","F","M"]].astype(int).sum(axis=1)

# 3) K-Means sobre variables transformadas/escaladas (concepto)
# X = scaler.fit_transform(np.log1p(rfm[["Recency","Frequency","Monetary"]]))
# kmeans = KMeans(n_clusters=2, random_state=42).fit(X)
# rfm["Cluster"] = kmeans.labels_

```

---

**Jose Antonio Enmanuel Reyes Arcos** - *Jr. Data Scientist & Jr. ML Engineer*

Especializado en modelamiento de riesgo crediticio, machine learning aplicado a banca y MLOps.

- LinkedIn: www.linkedin.com/in/josereyes98
- Email: j.reyes.arcos98@gmail.com

