import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, classification_report

st.set_page_config(page_title="ML Académico", page_icon="📚", layout="wide")

# ================================
# 1. CARGA DE DATOS
# ================================
@st.cache_data
def load_data():
    df = pd.read_csv("academic_performance_master.csv")

    # Crear variable objetivo: 1 = aprobado, 0 = reprobado
    df["Aprobado"] = (df["Nota_final"] >= 7).astype(int)

    # Limpiar nulos críticos para evitar errores en los modelos
    df = df.dropna(subset=["Nota_final", "Asistencia"])

    return df

df = load_data()

# ================================
# SIDEBAR
# ================================
st.sidebar.title("🔍 Navegación")
page = st.sidebar.radio(
    "Ir a:",
    ["🏠 Inicio", "📈 EDA", "🤖 Modelo Supervisado", "📌 Clustering K-Means"]
)

# ================================
# 🏠 INICIO
# ================================
if page == "🏠 Inicio":
    st.header("📚 Sistema de Análisis Académico")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total registros", len(df))
    col2.metric("Promedio Nota", round(df["Nota_final"].mean(), 2))
    col3.metric("Tasa Aprobación", f"{df['Aprobado'].mean()*100:.1f}%")

    st.markdown("---")
    st.write("""
    Esta aplicación implementa **dos modelos de aprendizaje automático** sobre el rendimiento académico:

    - 🔹 Un **modelo supervisado de clasificación** (Regresión Logística) que predice si un estudiante aprobará o reprobará.
    - 🔹 Un **modelo no supervisado de clustering** (K-Means) que agrupa estudiantes según sus notas y asistencia.

    Todo se basa en el dataset `academic_performance_master.csv` proporcionado por el docente.
    """)

# ================================
# 📈 EDA
# ================================
elif page == "📈 EDA":
    st.header("📈 Análisis Exploratorio")

    st.subheader("Estructura y estadísticas básicas")
    with st.expander("Ver información del dataset"):
        st.write("**Primeras filas:**")
        st.dataframe(df.head())
        st.write("**Información general:**")
        st.text(df.info(buf=None))
        st.write("**Estadísticas descriptivas:**")
        st.dataframe(df.describe())

    st.subheader("Distribución de Notas")
    fig, ax = plt.subplots()
    sns.histplot(df["Nota_final"], kde=True, ax=ax)
    ax.set_xlabel("Nota final")
    st.pyplot(fig)

    st.subheader("Distribución de Asistencia")
    fig, ax = plt.subplots()
    sns.histplot(df["Asistencia"], kde=True, ax=ax)
    ax.set_xlabel("Asistencia (%)")
    st.pyplot(fig)

    st.subheader("Relación Asistencia vs Nota")
    fig, ax = plt.subplots()
    sns.scatterplot(x=df["Asistencia"], y=df["Nota_final"], ax=ax)
    ax.set_xlabel("Asistencia (%)")
    ax.set_ylabel("Nota final")
    st.pyplot(fig)

# ================================
# 🤖 MODELO SUPERVISADO
# ================================
elif page == "🤖 Modelo Supervisado":
    st.header("🤖 Modelo Supervisado: Regresión Logística")

    st.write("""
    Este es un **modelo supervisado de clasificación**, porque aprende a partir de una **etiqueta conocida**:  
    `Aprobado` (1) / `Reprobado` (0).
    """)

    # Variables de entrada y salida
    X = df[["Nota_final", "Asistencia"]]
    y = df["Aprobado"]

    # Escalado
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # División train/test
    test_size = st.slider("Porcentaje de datos para prueba:", 0.1, 0.5, 0.3)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=42
    )

    # Entrenar modelo
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Predicciones
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = (y_pred == y_test).mean()

    st.subheader("🔎 Métricas del Modelo")
    st.write(f"**Accuracy (exactitud):** `{accuracy:.3f}`")

    # Interpretación del accuracy
    if accuracy >= 0.85:
        nivel = "muy bueno"
        comentario = "El modelo tiene un desempeño alto para predecir aprobación."
    elif accuracy >= 0.70:
        nivel = "aceptable"
        comentario = "El modelo tiene un desempeño razonable, aunque podría mejorarse."
    else:
        nivel = "bajo"
        comentario = "El modelo no predice tan bien, sería recomendable ajustar variables o probar otros modelos."

    st.info(f"""
    **¿Qué tan bien predice el modelo?**  
    - Nivel de desempeño: **{nivel.upper()}**  
    - Interpretación: {comentario}
    """)

    # Matriz de confusión
    st.subheader("📌 Matriz de Confusión")
    fig, ax = plt.subplots()
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", ax=ax)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    st.pyplot(fig)

    # Reporte de clasificación
    st.subheader("📄 Reporte de Clasificación")
    st.text(classification_report(y_test, y_pred))

    # Importancia de variables (coeficientes)
    st.subheader("📊 ¿Qué variables influyen más?")
    coefs = model.coef_[0]
    importancia = pd.DataFrame({
        "Variable": ["Nota_final", "Asistencia"],
        "Coeficiente": coefs,
        "Importancia_abs": abs(coefs)
    }).sort_values("Importancia_abs", ascending=False)

    st.dataframe(importancia[["Variable", "Coeficiente"]])

    # Interpretación de los coeficientes
    texto_importancia = []
    for var, coef in zip(["Nota_final", "Asistencia"], coefs):
        if coef > 0:
            efecto = "aumenta"
        else:
            efecto = "disminuye"
        texto_importancia.append(f"- Si **{var}** aumenta, la probabilidad de aprobar tiende a **{efecto}** (coeficiente = {coef:.3f}).")

    st.info("""
    **Interpretación de influencia de variables:**

    """ + "\n".join(texto_importancia) + """

    En este modelo, ambas variables (`Nota_final` y `Asistencia`) contribuyen a explicar si un estudiante aprueba,
    pero la más influyente es la que tiene mayor valor absoluto en el coeficiente.
    """)

# ================================
# 📌 K-MEANS
# ================================
elif page == "📌 Clustering K-Means":
    st.header("📌 Modelo No Supervisado: K-Means")

    st.write("""
    Este es un **modelo no supervisado**, porque **no usa etiquetas de salida** (no sabe quién aprobó o reprobó).  
    En lugar de predecir, **descubre grupos (clusters)** de estudiantes con comportamientos similares.
    """)

    # Variables para clustering
    X_cluster = df[["Nota_final", "Asistencia"]]

    # Número de clusters
    clusters = st.slider("Número de Clusters (K):", 2, 4, 3)
    kmeans = KMeans(n_clusters=clusters, random_state=42)

    df["Cluster"] = kmeans.fit_predict(X_cluster)

    # Gráfico de clusters
    st.subheader("📊 Gráfico de Clusters (Asistencia vs Nota_final)")
    fig, ax = plt.subplots()
    sns.scatterplot(
        x=df["Asistencia"],
        y=df["Nota_final"],
        hue=df["Cluster"],
        palette="viridis",
        ax=ax
    )

    # Centroides
    centroids = kmeans.cluster_centers_
    ax.scatter(
        centroids[:, 1],  # Asistencia
        centroids[:, 0],  # Nota_final
        s=200,
        c="red",
        marker="X",
        label="Centroides"
    )
    ax.set_xlabel("Asistencia (%)")
    ax.set_ylabel("Nota final")
    ax.legend()
    st.pyplot(fig)

    # Resumen por cluster
    st.subheader("📋 Resumen por Cluster")
    resumen = df.groupby("Cluster")[["Nota_final", "Asistencia"]].mean().round(2)
    st.dataframe(resumen)

    # Interpretación de grupos
    st.subheader("🧠 Interpretación de los grupos")

    interpretaciones = []
    for idx, row in resumen.iterrows():
        nota = row["Nota_final"]
        asis = row["Asistencia"]

        if nota >= 8 and asis >= 80:
            perfil = "Estudiantes de **alto rendimiento** (buenas notas y alta asistencia)."
        elif nota >= 7 and asis >= 60:
            perfil = "Estudiantes de **rendimiento medio**, con posibilidades de mejorar."
        else:
            perfil = "Estudiantes en **riesgo académico** (baja nota o baja asistencia)."

        interpretaciones.append(
            f"- Cluster {idx}: Nota media = {nota}, Asistencia media = {asis} → {perfil}"
        )

    st.info("""
    **Posibles perfiles de estudiantes por cluster:**

    """ + "\n".join(interpretaciones))

    st.markdown("""
    **Patrones comunes:**
    - A mayor asistencia, suele observarse una mayor nota promedio.
    - Existen grupos claramente diferenciados entre estudiantes con alto desempeño y estudiantes en riesgo.

    **Comportamientos atípicos:**
    - Dentro de un mismo cluster pueden existir estudiantes con comportamiento diferente a la mayoría,
      pero en general siguen el patrón del grupo.
    """)

    st.markdown("---")
    st.subheader("📌 Comparación entre modelos")

    st.write("""
    - La **Regresión Logística** es un **modelo supervisado**:  
      Se usa cuando el objetivo es **predecir** si un estudiante aprobará o reprobará.
    
    - El **K-Means** es un **modelo no supervisado**:  
      Se usa para **descubrir perfiles y patrones** entre los estudiantes sin usar la etiqueta de aprobado.

    **¿Qué modelo es mejor?**

    - Si el objetivo es **predecir** el resultado de un estudiante concreto →  
      El mejor modelo es el **supervisado (Regresión Logística)**.

    - Si el objetivo es **analizar grupos y perfiles de estudiantes** →  
      El más adecuado es el **no supervisado (K-Means)**.

    En la práctica real, **ambos modelos se complementan**:  
    uno ayuda a predecir y el otro a entender mejor los distintos tipos de estudiantes.
    """)

# ================================
# FIN DEL CÓDIGO
# ================================
