
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
import joblib

# Cargar la base de datos
df = pd.read_csv("insurance.csv")

# Eliminar registros duplicados y valores nulos
df = df.drop_duplicates().dropna()

# Mostrar informacion de la base de datos
print("Dimensiones:", df.shape)
print("\nPrimeros registros:")
print(df.head())

# Variables numericas y categoricas
numericas = ["age", "bmi", "children", "charges"]
categoricas = ["sex", "smoker", "region"]

# Preparar los datos
preprocesador = ColumnTransformer(
    transformers=[
        ("numericas", StandardScaler(), numericas),
        ("categoricas", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categoricas)
    ]
)

# Separar datos de entrenamiento y prueba
X_train, X_test = train_test_split(
    df, test_size=0.20, random_state=42
)

# Transformar los datos
X_train_procesado = preprocesador.fit_transform(X_train)
X_test_procesado = preprocesador.transform(X_test)

# Guardar el preprocesador
joblib.dump(preprocesador, "preprocesador.pkl")

print("\nDatos de entrenamiento:", X_train_procesado.shape)
print("Datos de prueba:", X_test_procesado.shape)
print("\nDatos preparados correctamente.")


# Entrenamiento del modelo K-means
from sklearn.cluster import KMeans

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Entrenar el modelo
kmeans.fit(X_train_procesado)

# Obtener los clusters
clusters_train = kmeans.predict(X_train_procesado)
clusters_test = kmeans.predict(X_test_procesado)

# Analizar los cargos medicos por cluster
datos_clusters = X_train.copy()
datos_clusters["cluster"] = clusters_train

promedios = datos_clusters.groupby(
    "cluster"
)["charges"].mean().sort_values()

# Asignar niveles de riesgo
niveles = ["Bajo", "Medio", "Alto"]

mapa_riesgo = {
    int(cluster): nivel
    for cluster, nivel in zip(promedios.index, niveles)
}

print("\nPromedio de cargos por cluster:")
print(promedios)

print("\nClasificacion de riesgo:")
for cluster, riesgo in mapa_riesgo.items():
    print(f"Cluster {cluster}: Riesgo {riesgo}")

# Guardar modelo y niveles de riesgo
joblib.dump(kmeans, "modelo_kmeans.pkl")
joblib.dump(mapa_riesgo, "mapa_riesgo.pkl")

print("\nModelo K-means entrenado correctamente.")


# Entrenamiento del modelo SVM
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Crear modelo SVM
svm = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    random_state=42
)

# Entrenar el modelo
svm.fit(X_train_procesado, clusters_train)

# Realizar predicciones
predicciones = svm.predict(X_test_procesado)

# Evaluar el modelo
precision = accuracy_score(
    clusters_test, predicciones
)

print("\nResultados del modelo SVM:")
print(f"Exactitud: {precision * 100:.2f}%")

print("\nReporte de clasificacion:")
print(classification_report(
    clusters_test, predicciones
))

# Crear matriz de confusion
matriz = confusion_matrix(
    clusters_test, predicciones
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    matriz,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Matriz de confusion - SVM")
plt.xlabel("Cluster predicho")
plt.ylabel("Cluster de referencia")
plt.tight_layout()

# Guardar grafica
plt.savefig("matriz_confusion.png", dpi=300)
plt.close()

# Guardar modelo SVM
joblib.dump(svm, "modelo_svm.pkl")

print("\nModelo SVM entrenado correctamente.")
