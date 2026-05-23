"""Configuración central del proyecto WorldCup ML.

Este módulo agrupa rutas, nombres de artefactos, hiperparámetros y valores
por defecto para evitar constantes dispersas en pipelines, controladores y
scripts auxiliares.
"""

import os


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
TEMPLATES_DIR = os.path.join(ROOT, "templates")
STATIC_DIR = os.path.join(ROOT, "static")

DEFAULT_DATASET_FILENAME = "WorldCupMatches.csv"
AUGMENTED_DATASET_FILENAME = "WorldCupMatches_augmented.csv"
HISTORIAL_FILENAME = "predicciones_historial.csv"

SUPERVISED_PIPELINE_FILENAME = "supervised_pipeline.pkl"
CLUSTERING_PIPELINE_FILENAME = "clustering_pipeline.pkl"
SUPERVISED_META_FILENAME = "supervised_meta.json"
CLUSTERING_META_FILENAME = "clustering_meta.json"

DEFAULT_DATASET_PATH = os.path.join(DATA_DIR, DEFAULT_DATASET_FILENAME)
AUGMENTED_DATASET_PATH = os.path.join(DATA_DIR, AUGMENTED_DATASET_FILENAME)
HISTORIAL_PATH = os.path.join(DATA_DIR, HISTORIAL_FILENAME)
SUPERVISED_PIPELINE_PATH = os.path.join(MODELS_DIR, SUPERVISED_PIPELINE_FILENAME)
CLUSTERING_PIPELINE_PATH = os.path.join(MODELS_DIR, CLUSTERING_PIPELINE_FILENAME)
SUPERVISED_META_PATH = os.path.join(MODELS_DIR, SUPERVISED_META_FILENAME)
CLUSTERING_META_PATH = os.path.join(MODELS_DIR, CLUSTERING_META_FILENAME)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
DEFAULT_YEAR = 2026
DEFAULT_ATTENDANCE = 50000.0
DEFAULT_RANDOM_STATE = 42

K_RANGE_MIN = 2
K_RANGE_MAX = 8
CLUSTERING_BASE_N_INIT = 10
CLUSTERING_FINAL_N_INIT = 20
CLUSTERING_MAX_ITER = 500
CLUSTERING_ALGORITHM = "lloyd"
EDA_SCATTER_SAMPLE_SIZE = 200

SUPERVISED_DEFAULT_PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    # Balanceamos clases porque win/draw/loss no aparecen con la misma frecuencia.
    "class_weight": "balanced",
    "random_state": DEFAULT_RANDOM_STATE,
    "n_jobs": -1,
}

SUPERVISED_PARAM_GRID = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [5, 10, 15, None],
    "classifier__min_samples_leaf": [3, 5, 10],
    "classifier__max_features": ["sqrt", "log2"],
}


os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)