# =============================================================================
# IMPORTS
# =============================================================================

import copy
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
    KNNBasic,
    NormalPredictor,
    accuracy,
)
from surprise.model_selection import GridSearchCV
from surprise.reader import Reader

# =============================================================================
# CONSTANTES
# =============================================================================

SEED = 311
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

# =============================================================================
# CONFIGURACIÓN DE MATPLOTLIB
# =============================================================================

FIGURE_FACECOLOR = "#252830"
GCA_FACECOLOR = "#30343F"
TEXT_COLOR = "#E0E0E0"
GRID_ALPHA = 0.25
GRID_COLOR = "#747987"
COLOR = "#6C9BD2"
EDGECOLOR = GCA_FACECOLOR

# Histogramas.
HIST_BINS = 30

# Diagramas de barras.
BAR_WIDTH = 0.4

# Configuración global de Matplotlib.
plt.rcParams.update(
    {
        "figure.facecolor": FIGURE_FACECOLOR,
        "axes.facecolor": GCA_FACECOLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "grid.color": GRID_COLOR,
        "grid.alpha": GRID_ALPHA,
        "figure.autolayout": True,
    }
)

# =============================================================================
# EJERCICIOS DE LA PRÁCTICA
# =============================================================================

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
    edgecolor=EDGECOLOR,
    color=COLOR,
)

plt.title("Número de puntuaciones por usuario")
plt.xlabel("Número de puntuaciones")
plt.ylabel("Número de usuarios")
plt.grid(axis="y")

print("Mostrando histograma: Número de puntuaciones por usuario...")
plt.show()
print("Histograma cerrado.\n")

# Histograma del número de puntuaciones por película.
plt.figure()

plt.hist(
    ratings_per_movie,
    bins=HIST_BINS,
    edgecolor=EDGECOLOR,
    color=COLOR,
)

plt.title("Número de puntuaciones por película")
plt.xlabel("Número de puntuaciones")
plt.ylabel("Número de películas")
plt.grid(axis="y")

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
    edgecolor=EDGECOLOR,
    color=COLOR,
)

plt.title("Media de puntuaciones por usuario")
plt.xlabel("Media de puntuaciones")
plt.ylabel("Número de usuarios")
plt.grid(axis="y")

print("Mostrando histograma: Media de puntuaciones por usuario...")
plt.show()
print("Histograma cerrado.\n")

# Histograma de la media de puntuaciones por película.
plt.figure()

plt.hist(
    mean_ratings_per_movie,
    bins=HIST_BINS,
    edgecolor=EDGECOLOR,
    color=COLOR,
)

plt.title("Media de puntuaciones por película")
plt.xlabel("Media de puntuaciones")
plt.ylabel("Número de películas")
plt.grid(axis="y")

print("Mostrando histograma: Media de puntuaciones por película...")
plt.show()
print("Histograma cerrado.")

print("""
# =============================================================================
# EJERCICIO 6
# =============================================================================
""")

# Contar el número de veces que aparece cada puntuación.
ratings_distribution = ratings_df["rating"].value_counts().sort_index()

# Diagrama de barras de la distribución de las puntuaciones.
plt.figure()

plt.bar(
    ratings_distribution.index,
    ratings_distribution.values,
    color=COLOR,
    edgecolor=EDGECOLOR,
    width=BAR_WIDTH,
)

plt.title("Distribución de las puntuaciones")
plt.xlabel("Puntuación")
plt.ylabel("Número de puntuaciones")
plt.xticks(
    np.arange(0.5, 5.1, 0.5),
)
plt.grid(axis="y")

print("Mostrando diagrama de barras: Distribución de las puntuaciones...")
plt.show()
print("Diagrama de barras cerrado.")

print("""
# =============================================================================
# EJERCICIO 7
# =============================================================================
""")

# -----------------------------------------------------------------------------
# Preparación del dataset de Surprise
# -----------------------------------------------------------------------------

# Definir el rango de puntuaciones del dataset.
reader = Reader(rating_scale=(0.5, 5))

# Crear el dataset de Surprise a partir del DataFrame.
data = Dataset.load_from_df(
    ratings_df[["userId", "movieId", "rating"]],
    reader,
)

# -----------------------------------------------------------------------------
# Función para crear los folds externos
# -----------------------------------------------------------------------------


def set_my_folds(dataset, nfolds=5, shuffle=True):

    # Obtener las puntuaciones originales del dataset.
    raw_ratings = dataset.raw_ratings

    # Mezclar las puntuaciones para crear particiones aleatorias.
    if shuffle:
        raw_ratings = random.sample(raw_ratings, len(raw_ratings))

    # Calcular el tamaño de cada partición.
    chunk_size = int(len(raw_ratings) / nfolds)

    # Crear los índices de inicio de cada partición.
    thresholds = [chunk_size * i for i in range(nfolds)]

    folds = []

    # Crear los conjuntos de entrenamiento y test.
    for threshold in thresholds:

        test_ratings = raw_ratings[threshold : threshold + chunk_size]

        train_ratings = raw_ratings[:threshold] + raw_ratings[threshold + chunk_size :]

        folds.append((train_ratings, test_ratings))

    return folds


# Crear los cinco folds externos.
folds = set_my_folds(data, nfolds=5)

print("Número de folds externos:", len(folds))


# -----------------------------------------------------------------------------
# Grid Search interno
# -----------------------------------------------------------------------------

# Definir los hiperparámetros que se van a probar.
param_grid = {
    "k": [20, 40, 60],
    "min_k": [1, 2, 5],
    "sim_options": {
        "name": ["cosine"],
        "min_support": [1, 2, 5],
    },
}

# Almacenar los resultados de las búsquedas internas.
grid_results = []

# Ejecutar el Grid Search en cada fold externo.
for fold_index, (train_ratings, test_ratings) in enumerate(folds, start=1):

    print(f"\nGrid Search del fold {fold_index}...")

    # Crear una copia del dataset y asignar las puntuaciones de entrenamiento.
    train_data = copy.deepcopy(data)
    train_data.raw_ratings = train_ratings

    # Configurar la búsqueda de hiperparámetros.
    grid_search = GridSearchCV(
        KNNBasic,
        param_grid,
        measures=["mae"],
        cv=3,
        n_jobs=-1,
    )

    # Ejecutar la validación cruzada interna.
    grid_search.fit(train_data)

    # Obtener los mejores hiperparámetros de este fold.
    best_params = grid_search.best_params["mae"]
    best_score = grid_search.best_score["mae"]

    print("Mejores hiperparámetros:", best_params)
    print("MAE medio de validación:", best_score)

    # Guardar los resultados de todas las combinaciones probadas.
    grid_results.append(grid_search.cv_results)


# -----------------------------------------------------------------------------
# Selección de una configuración global de KNNBasic
# -----------------------------------------------------------------------------

# Acumular el MAE medio de cada combinación en los cinco folds.
mean_mae_per_params = {}

for results in grid_results:

    for params, mean_mae in zip(
        results["params"],
        results["mean_test_mae"],
    ):

        # Identificar cada combinación mediante sus hiperparámetros.
        params_key = (
            params["k"],
            params["min_k"],
            params["sim_options"]["name"],
            params["sim_options"]["min_support"],
        )

        mean_mae_per_params.setdefault(params_key, []).append(mean_mae)


# Calcular el MAE medio de cada combinación entre los folds.
global_mean_mae = {
    params: np.mean(scores) for params, scores in mean_mae_per_params.items()
}

# Seleccionar la combinación con menor MAE medio.
best_params_key = min(
    global_mean_mae,
    key=global_mean_mae.get,
)

best_k, best_min_k, best_similarity, best_min_support = best_params_key

best_knn_params = {
    "k": best_k,
    "min_k": best_min_k,
    "sim_options": {
        "name": best_similarity,
        "min_support": best_min_support,
    },
}

print("\nMejor configuración global de KNNBasic:")
print(best_knn_params)
print("MAE medio:", global_mean_mae[best_params_key])


# -----------------------------------------------------------------------------
# Evaluación externa de los algoritmos
# -----------------------------------------------------------------------------

# Almacenar los resultados MAE de cada algoritmo.
mae_results = {
    "NormalPredictor": [],
    "SVD": [],
    "KNNBasic optimizado": [],
    "KNNBasic coseno": [],
}

# Evaluar los algoritmos en cada fold externo.
for fold_index, (train_ratings, test_ratings) in enumerate(folds, start=1):

    print(f"\nEvaluación del fold {fold_index}")

    # Crear el conjunto de entrenamiento.
    train_data = copy.deepcopy(data)
    train_data.raw_ratings = train_ratings
    trainset = train_data.build_full_trainset()

    # Crear el conjunto de test.
    test_data = copy.deepcopy(data)
    test_data.raw_ratings = test_ratings
    testset = test_data.construct_testset(raw_testset=test_ratings)

    # Definir los cuatro algoritmos.
    algorithms = {
        "NormalPredictor": NormalPredictor(),
        "SVD": SVD(),
        "KNNBasic optimizado": KNNBasic(
            k=best_k,
            min_k=best_min_k,
            sim_options={
                "name": best_similarity,
                "min_support": best_min_support,
            },
        ),
        "KNNBasic coseno": KNNBasic(
            sim_options={
                "name": "cosine",
            },
        ),
    }

    # Entrenar y evaluar cada algoritmo.
    for name, algorithm in algorithms.items():

        algorithm.fit(trainset)

        predictions = algorithm.test(testset)

        mae = accuracy.mae(
            predictions,
            verbose=False,
        )

        mae_results[name].append(mae)

        print(f"{name}: MAE = {mae:.4f}")

# -----------------------------------------------------------------------------
# Resultados finales
# -----------------------------------------------------------------------------

print("\nMAE medio de los cinco folds:")

for name, scores in mae_results.items():

    print(
        f"{name}: "
        f"{np.mean(scores):.4f} "
        f"(desviación típica: {np.std(scores):.4f})"
    )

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
