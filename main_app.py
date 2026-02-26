import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------
# CONFIGURACIÓN GENERAL
# ---------------------------------------------------

st.set_page_config(page_title="Clasificador IRIS", layout="wide")

st.title("🌸 Clasificador Interactivo - Dataset IRIS")
st.markdown("Aplicación pedagógica para clasificación supervisada.")

# ---------------------------------------------------
# CARGA DE DATOS
# ---------------------------------------------------

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
target_names = iris.target_names

# ---------------------------------------------------
# SIDEBAR - CONFIGURACIÓN
# ---------------------------------------------------

st.sidebar.header("⚙ Configuración del Modelo")

model_option = st.sidebar.selectbox(
    "Seleccione el modelo",
    ("Logistic Regression", "KNN", "Decision Tree")
)

test_size = st.sidebar.slider("Proporción Test", 0.1, 0.5, 0.2, 0.05)

use_scaler = st.sidebar.checkbox("Usar Normalización (StandardScaler)", True)

# Hiperparámetros dinámicos
if model_option == "KNN":
    k_value = st.sidebar.slider("Número de vecinos (K)", 1, 15, 5)

if model_option == "Decision Tree":
    max_depth = st.sidebar.slider("Profundidad máxima", 1, 10, 3)

# ---------------------------------------------------
# DIVISIÓN DE DATOS
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

if use_scaler:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

# ---------------------------------------------------
# SELECCIÓN DEL MODELO
# ---------------------------------------------------

if model_option == "Logistic Regression":
    model = LogisticRegression(max_iter=200)

elif model_option == "KNN":
    model = KNeighborsClassifier(n_neighbors=k_value)

elif model_option == "Decision Tree":
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)

# Entrenamiento
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------------------------------------------
# MÉTRICAS
# ---------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Accuracy")
    st.metric("Precisión del modelo", f"{accuracy:.4f}")

with col2:
    st.subheader("📄 Classification Report")
    st.text(classification_report(y_test, y_pred, target_names=target_names))

# ---------------------------------------------------
# MATRIZ DE CONFUSIÓN
# ---------------------------------------------------

st.subheader("📌 Matriz de Confusión")

cm = confusion_matrix(y_test, y_pred)
fig_cm, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names)
plt.xlabel("Predicción")
plt.ylabel("Real")
st.pyplot(fig_cm)

# ---------------------------------------------------
# VISUALIZACIÓN INTERACTIVA
# ---------------------------------------------------

st.subheader("🌼 Visualización de Datos")

fig_scatter = px.scatter(
    X,
    x=iris.feature_names[0],
    y=iris.feature_names[1],
    color=[target_names[i] for i in y],
    title="Distribución de clases"
)

st.plotly_chart(fig_scatter)

# ---------------------------------------------------
# IMPORTANCIA DE VARIABLES (SI APLICA)
# ---------------------------------------------------

if model_option == "Decision Tree":
    st.subheader("🌳 Importancia de Variables")

    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        "Feature": iris.feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    fig_imp = px.bar(feat_df, x="Feature", y="Importance")
    st.plotly_chart(fig_imp)

# ---------------------------------------------------
# INTERFAZ DE PREDICCIÓN MANUAL
# ---------------------------------------------------

st.subheader("🔍 Validar Nueva Entrada")

input_data = []

for feature in iris.feature_names:
    value = st.number_input(f"Ingrese {feature}", float(X[feature].min()), float(X[feature].max()))
    input_data.append(value)

if st.button("Predecir Clase"):
    input_array = np.array(input_data).reshape(1, -1)

    if use_scaler:
        input_array = scaler.transform(input_array)

    prediction = model.predict(input_array)
    predicted_class = target_names[prediction[0]]

    st.success(f"🌺 Clase Predicha: {predicted_class}")

# ---------------------------------------------------
# EXPLICACIÓN PEDAGÓGICA
# ---------------------------------------------------

with st.expander("📘 Explicación Pedagógica"):
    st.markdown("""
    - Logistic Regression: modelo lineal probabilístico.
    - KNN: clasifica según vecinos más cercanos.
    - Decision Tree: divide el espacio mediante reglas.
    - Accuracy: proporción de aciertos.
    - Matriz de confusión: muestra errores por clase.
    """)
