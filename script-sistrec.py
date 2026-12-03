# =============================================================================
# IMPORTS
# =============================================================================

import random
import zipfile
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from surprise import (
    SVD,
    Dataset,
    accuracy,
)

# =============================================================================
# CONSTANTES
# =============================================================================

SEED = 311
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

HIST_BINS = 30
HIST_EDGECOLOR = "white"
HIST_COLOR = "blue"
HIST_GRID_ALPHA = 0.3
HIST_GRID_COLOR = "lightgrey"

print("""
# =============================================================================
# EJERCICIO 1
# =============================================================================
""")

# Establecer semilla para hacer el código reproducible.
print("Semilla:", SEED)
random.seed(SEED)
np.random.seed(SEED)

print("""
# =============================================================================
# EJERCICIO 2
# =============================================================================
""")

# Preguntar al usuario cómo desea cargar el dataset.
print("¿Cómo deseas obtener el dataset?")
print("1. Descargar el dataset desde internet.")
print("2. Cargar el dataset desde el disco.")

while True:
    option = input("Selecciona una opción (1/2): ").strip()

    if option in ("1", "2"):
        break

    print("Opción no válida. Introduce 1 o 2.")

if option == "1":

    # Descargar el dataset.
    print("\nDescargando dataset...")

    response = requests.get(DATASET_URL)
    response.raise_for_status()

    # Abrir el archivo ZIP y cargar ratings.csv.
    with zipfile.ZipFile(BytesIO(response.content)) as archivo:
        with archivo.open("ml-latest-small/ratings.csv") as fichero:
            ratings_df = pd.read_csv(fichero)

    print("Dataset descargado y cargado correctamente.\n")

else:

    # Cargar el dataset desde el disco.
    print("\nCargando dataset desde el disco...")

    ratings_df = pd.read_csv("ml-latest-small/ratings.csv")

    print("Dataset cargado correctamente.\n")

# Mostrar las primeras filas del DataFrame.
print(ratings_df.head())

# Comprobar si existen valores NA.
print("\nValores NA:")
print(ratings_df.isna().sum())

# Comprobar si existen muestras duplicadas.
print("\nMuestras duplicadas:")
print(ratings_df.duplicated().sum())

# Eliminar filas con valores NA y muestras duplicadas.
ratings_df = ratings_df.dropna()
ratings_df = ratings_df.drop_duplicates()

# Exploración inicial del dataset.
print("\nExploración inicial:")

print("Número de usuarios:", ratings_df["userId"].nunique())
print("Número de películas:", ratings_df["movieId"].nunique())
print("Número de puntuaciones:", len(ratings_df))

print("""
# =============================================================================
# EJERCICIO 3
# =============================================================================
""")

# Contar el número de puntuaciones por película.
ratings_per_movie = ratings_df.groupby("movieId")["rating"].count()

# Obtener las películas con al menos 5 puntuaciones.
movies_to_keep = ratings_per_movie[ratings_per_movie >= 5].index

# Filtrar el DataFrame.
ratings_df = ratings_df[ratings_df["movieId"].isin(movies_to_keep)]

print("Después de eliminar películas con menos de 5 puntuaciones:")
print("Número de películas:", ratings_df["movieId"].nunique())

# Contar el número de puntuaciones por usuario.
ratings_per_user = ratings_df.groupby("userId")["rating"].count()

# Obtener los usuarios con al menos 15 puntuaciones.
users_to_keep = ratings_per_user[ratings_per_user >= 15].index

# Filtrar el DataFrame.
ratings_df = ratings_df[ratings_df["userId"].isin(users_to_keep)]

print("\nDespués de eliminar usuarios con menos de 15 puntuaciones:")
print("Número de usuarios:", ratings_df["userId"].nunique())
print("Número de películas:", ratings_df["movieId"].nunique())
print("Número de puntuaciones:", len(ratings_df))

print("""
# =============================================================================
# EJERCICIO 4
# =============================================================================
""")

# Calcular el número de puntuaciones por usuario.
ratings_per_user = ratings_df.groupby("userId")["rating"].count()

# Calcular el número de puntuaciones por película.
ratings_per_movie = ratings_df.groupby("movieId")["rating"].count()

# Histograma del número de puntuaciones por usuario.
plt.figure()
plt.hist(
    ratings_per_user,
    bins=HIST_BINS,
    edgecolor=HIST_EDGECOLOR,
    color=HIST_COLOR,
)

plt.title("Número de puntuaciones por usuario")
plt.xlabel("Número de puntuaciones")
plt.ylabel("Número de usuarios")
plt.grid(
    axis="y",
    alpha=HIST_GRID_ALPHA,
    color=HIST_GRID_COLOR,
)

print("Mostrando histograma: Número de puntuaciones por usuario...")
plt.show()
print("Histograma cerrado.\n")

# Histograma del número de puntuaciones por película.
plt.figure()
plt.hist(
    ratings_per_movie,
    bins=HIST_BINS,
    edgecolor=HIST_EDGECOLOR,
    color=HIST_COLOR,
)

plt.title("Número de puntuaciones por película")
plt.xlabel("Número de puntuaciones")
plt.ylabel("Número de películas")
plt.grid(
    axis="y",
    alpha=HIST_GRID_ALPHA,
    color=HIST_GRID_COLOR,
)

print("Mostrando histograma: Número de puntuaciones por película...")
plt.show()
print("Histograma cerrado.")

print("""
# =============================================================================
# EJERCICIO 5
# =============================================================================
""")

# Calcular la media de las puntuaciones por usuario.
mean_ratings_per_user = ratings_df.groupby("userId")["rating"].mean()

# Calcular la media de las puntuaciones por película.
mean_ratings_per_movie = ratings_df.groupby("movieId")["rating"].mean()

# Histograma de la media de puntuaciones por usuario.
plt.figure()
plt.hist(
    mean_ratings_per_user,
    bins=HIST_BINS,
    edgecolor=HIST_EDGECOLOR,
    color=HIST_COLOR,
)

plt.title("Media de puntuaciones por usuario")
plt.xlabel("Media de puntuaciones")
plt.ylabel("Número de usuarios")
plt.grid(
    axis="y",
    alpha=HIST_GRID_ALPHA,
    color=HIST_GRID_COLOR,
)

print("Mostrando histograma: Media de puntuaciones por usuario...")
plt.show()
print("Histograma cerrado.\n")

# Histograma de la media de puntuaciones por película.
plt.figure()
plt.hist(
    mean_ratings_per_movie,
    bins=HIST_BINS,
    edgecolor=HIST_EDGECOLOR,
    color=HIST_COLOR,
)

plt.title("Media de puntuaciones por película")
plt.xlabel("Media de puntuaciones")
plt.ylabel("Número de películas")
plt.grid(
    axis="y",
    alpha=HIST_GRID_ALPHA,
    color=HIST_GRID_COLOR,
)

print("Mostrando histograma: Media de puntuaciones por película...")
plt.show()
print("Histograma cerrado.")

print("""
# =============================================================================
# EJERCICIO 6
# =============================================================================
""")

print("""
# =============================================================================
# EJERCICIO 7
# =============================================================================
""")

print("""
# =============================================================================
# EJERCICIO 8
# =============================================================================
""")

print("""
# =============================================================================
# EJERCICIO 9
# =============================================================================
""")

print("""
# =============================================================================
# EJERCICIO 10
# =============================================================================
""")
