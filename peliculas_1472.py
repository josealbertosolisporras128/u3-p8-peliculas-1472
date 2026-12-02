import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
print("jose solis nc 1472")
# --- PASO 2: Creación del Dataset de Plataforma de Streaming ---
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 54: Agrupación de películas en plataforma de streaming
datos_peliculas = {
    "Movie_ID": [f"MOV-{i:03d}" for i in range(1, 13)],
    "Presupuesto_Millones": [2, 3, 1.5, 4, 180, 220, 200, 250, 35, 45, 30, 40],
    "Recaudacion_Millones": [8, 12, 6, 15, 750, 920, 850, 1100, 95, 120, 85, 110],
    "Genero": [
        "Cine Indie", "Documental", "Cine Arte", "Terror Bajo Costo",
        "Superhéroes", "Ciencia Ficción", "Blockbuster", "Superhéroes",
        "Comedia", "Drama", "Romance", "Comedia"
    ]
}

df = pd.DataFrame(datos_peliculas)
df.to_csv("datos/catalogo_peliculas.csv", index=False)
print("--- DATOS ORIGINALES DE PELÍCULAS ---")
print(df.head(6))

# --- PASO 3: Preprocesamiento y Escalado de Datos ---
# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Presupuesto_Millones", "Recaudacion_Millones"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# --- PASO 4: Entrenamiento del Modelo K-Means ---
# Definimos 3 grupos (clusters) de películas
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada película a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)
print("\n--- PELÍCULAS AGRUPADAS POR EL MODELO ---")
print(df[["Movie_ID", "Presupuesto_Millones", "Recaudacion_Millones", "Segmento"]])

# --- PASO 5: Motor de Recomendación de Contenido ---
# Diccionario de recomendaciones estratégicas por segmento detectado
# (Con random_state=42: Grupo 0 = Presupuesto Medio, Grupo 1 = Superproducciones, Grupo 2 = Bajo Presupuesto)
catalogo_recomendaciones = {
    0: "Destacar en 'Tendencias del Fin de Semana' y comedias/dramas familiares",
    1: "Banner Principal VIP, Estrenos IMAX y maratones de Blockbusters",
    2: "Sección 'Joyas Ocultas', Cine de Autor y festivales independientes"
}

# Mapeamos la recomendación según el segmento asignado
df["Estrategia_Recomendada"] = df["Segmento"].map(catalogo_recomendaciones)
print("\n--- SISTEMA DE RECOMENDACIÓN DE STREAMING ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Película {fila['Movie_ID']} [{fila['Genero']}] (Grupo {fila['Segmento']}) -> Acción: {fila['Estrategia_Recomendada']}")

# --- PASO 6: Visualización Gráfica de los Clústeres ---
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Presupuesto_Millones",
    y="Recaudacion_Millones",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Películas en Plataforma de Streaming", fontsize=14)
plt.xlabel("Presupuesto (Millones $ USD)", fontsize=11)
plt.ylabel("Recaudación en Taquilla (Millones $ USD)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

print("jose solis nc 1472")
