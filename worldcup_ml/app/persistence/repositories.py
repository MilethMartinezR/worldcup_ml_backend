"""
Capa de Persistencia — Repositorios de acceso a datos
WorldCup ML · UPTC

DatasetRepository   → Carga y limpieza de WorldCupMatches.csv
ModelRepository     → Carga de pipelines .pkl serializados
ResultadosRepository→ Historial de predicciones en CSV local
"""

import csv
import json
import logging
import os
import sys
from datetime import datetime
from typing import Optional

import joblib
import pandas as pd

from config import (
    CLUSTERING_META_PATH,
    CLUSTERING_PIPELINE_PATH,
    DEFAULT_DATASET_PATH,
    HISTORIAL_PATH,
    SUPERVISED_META_PATH,
    SUPERVISED_PIPELINE_PATH,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.data_utils import load_and_clean

logger = logging.getLogger(__name__)

# ─── Rutas por defecto ────────────────────────────────────────────────────────
DATASET_PATH = DEFAULT_DATASET_PATH
SUPERVISED_PKL = SUPERVISED_PIPELINE_PATH
CLUSTERING_PKL = CLUSTERING_PIPELINE_PATH
SUPERVISED_META = SUPERVISED_META_PATH
CLUSTERING_META = CLUSTERING_META_PATH

HISTORIAL_COLS = [
    "timestamp", "stadium", "city", "home_team", "away_team",
    "attendance", "year", "prediction", "confidence",
    "prob_win", "prob_draw", "prob_loss", "interpretation",
]


# ─── DatasetRepository ────────────────────────────────────────────────────────
class DatasetRepository:
    """Carga y cachea el dataset limpio en memoria.

    Args:
        csv_path (str): Ruta al CSV histórico.
    """

    _cache: Optional[pd.DataFrame] = None
    _csv_path: str = DATASET_PATH

    @classmethod
    def configure(cls, csv_path: str) -> None:
        """Configura la ruta al CSV.

        Args:
            csv_path (str): Ruta absoluta o relativa al archivo histórico.

        Returns:
            None: Actualiza la ruta interna y limpia la caché.
        """
        cls._csv_path = csv_path
        cls._cache = None  # Invalidar caché

    @classmethod
    def load(cls) -> pd.DataFrame:
        """Carga y retorna el dataset limpio.

        Returns:
            pd.DataFrame: Dataset procesado por `utils.data_utils.load_and_clean`.

        Raises:
            FileNotFoundError: Si el CSV no existe en la ruta configurada.
        """
        if cls._cache is not None:
            return cls._cache.copy()

        if not os.path.exists(cls._csv_path):
            raise FileNotFoundError(
                f"Dataset no encontrado: {cls._csv_path}\n"
                f"Descarga el CSV histórico y colócalo en: {DEFAULT_DATASET_PATH}"
            )

        logger.info("Cargando dataset desde %s", cls._csv_path)
        df = load_and_clean(cls._csv_path)
        cls._cache = df
        logger.info("Dataset cargado: %d registros.", len(df))
        return df.copy()

    @classmethod
    def is_available(cls) -> bool:
        return os.path.exists(cls._csv_path)

    @classmethod
    def invalidate_cache(cls) -> None:
        cls._cache = None


# ─── ModelRepository ──────────────────────────────────────────────────────────
class ModelRepository:
    """Carga y cachea los modelos serializados.

    Args:
        path (str): Ruta al artefacto serializado.
    """

    _supervised_pipeline = None
    _clustering_pipeline = None

    @classmethod
    def load_supervised(cls, path: str = SUPERVISED_PKL):
        """Carga el pipeline supervisado y lo envuelve en `PredictionPipeline`.

        Args:
            path (str, optional): Ruta al `.pkl` del modelo supervisado.

        Returns:
            PredictionPipeline: Pipeline listo para inferencia.

        Raises:
            FileNotFoundError: Si el archivo no existe.
        """
        if cls._supervised_pipeline is not None:
            return cls._supervised_pipeline

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Pipeline supervisado no encontrado: {path}\n"
                "Ejecuta: python train_all.py --data data/WorldCupMatches.csv"
            )

        logger.info("Cargando pipeline supervisado desde %s", path)

        # Importar PredictionPipeline aquí para evitar importación circular
        from pipelines.predict import PredictionPipeline
        dataset_path = DATASET_PATH if os.path.exists(DATASET_PATH) else None
        pp = PredictionPipeline(
            supervised_path=path,
            clustering_path=CLUSTERING_PKL if os.path.exists(CLUSTERING_PKL) else path,
            dataset_path=dataset_path,
        )
        cls._supervised_pipeline = pp
        logger.info("Pipeline supervisado cargado.")
        return cls._supervised_pipeline

    @classmethod
    def load_clustering(cls, path: str = CLUSTERING_PKL):
        """Carga el pipeline de clustering y lo envuelve en `PredictionPipeline`.

        Args:
            path (str, optional): Ruta al `.pkl` del modelo de clustering.

        Returns:
            PredictionPipeline: Pipeline listo para inferencia.

        Raises:
            FileNotFoundError: Si el archivo no existe.
        """
        if cls._clustering_pipeline is not None:
            return cls._clustering_pipeline

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Pipeline de clustering no encontrado: {path}\n"
                "Ejecuta: python train_all.py --data data/WorldCupMatches.csv"
            )

        logger.info("Cargando pipeline de clustering desde %s", path)
        from pipelines.predict import PredictionPipeline
        dataset_path = DATASET_PATH if os.path.exists(DATASET_PATH) else None
        pp = PredictionPipeline(
            supervised_path=SUPERVISED_PKL if os.path.exists(SUPERVISED_PKL) else path,
            clustering_path=path,
            dataset_path=dataset_path,
        )
        cls._clustering_pipeline = pp
        logger.info("Pipeline de clustering cargado.")
        return cls._clustering_pipeline

    @classmethod
    def load_meta_supervised(cls) -> dict:
        if not os.path.exists(SUPERVISED_META):
            return {}
        with open(SUPERVISED_META, "r", encoding="utf-8") as f:
            return json.load(f)

    @classmethod
    def load_meta_clustering(cls) -> dict:
        if not os.path.exists(CLUSTERING_META):
            return {}
        with open(CLUSTERING_META, "r", encoding="utf-8") as f:
            return json.load(f)

    @classmethod
    def supervised_available(cls) -> bool:
        return os.path.exists(SUPERVISED_PKL)

    @classmethod
    def clustering_available(cls) -> bool:
        return os.path.exists(CLUSTERING_PKL)

    @classmethod
    def invalidate_cache(cls) -> None:
        cls._supervised_pipeline = None
        cls._clustering_pipeline = None


# ─── ResultadosRepository ─────────────────────────────────────────────────────
class ResultadosRepository:
    """Persiste y recupera el historial de predicciones en CSV.

    Args:
        path (str): Ruta del archivo de historial.
    """

    def __init__(self, path: str = HISTORIAL_PATH):
        """Inicializa el repositorio y asegura que el CSV exista.

        Args:
            path (str, optional): Ruta del archivo de historial.
        """
        self._path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Crea el CSV con cabeceras si no existe."""
        if not os.path.exists(self._path):
            with open(self._path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=HISTORIAL_COLS)
                writer.writeheader()

    def save(self, prediccion_data: dict) -> None:
        """Guarda una predicción en el historial.

        Args:
            prediccion_data (dict): Datos a persistir con claves compatibles con `HISTORIAL_COLS`.

        Returns:
            None: Agrega una fila al archivo CSV.
        """
        row = {
            "timestamp":     prediccion_data.get("timestamp", datetime.now().isoformat()),
            "stadium":       prediccion_data.get("stadium", ""),
            "city":          prediccion_data.get("city", ""),
            "home_team":     prediccion_data.get("home_team", ""),
            "away_team":     prediccion_data.get("away_team", ""),
            "attendance":    prediccion_data.get("attendance", 0),
            "year":          prediccion_data.get("year", 0),
            "prediction":    prediccion_data.get("prediction", ""),
            "confidence":    prediccion_data.get("confidence", 0),
            "prob_win":      prediccion_data.get("prob_win", 0),
            "prob_draw":     prediccion_data.get("prob_draw", 0),
            "prob_loss":     prediccion_data.get("prob_loss", 0),
            "interpretation":prediccion_data.get("interpretation", ""),
        }
        with open(self._path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORIAL_COLS)
            writer.writerow(row)
        logger.debug("Predicción guardada en historial: %s", row["timestamp"])

    def load_all(self) -> list[dict]:
        """Retorna todas las predicciones del historial.

        Returns:
            list[dict]: Registros ordenados de más reciente a más antiguo.
        """
        if not os.path.exists(self._path):
            return []
        try:
            df = pd.read_csv(self._path)
            df = df.sort_values("timestamp", ascending=False)
            return df.fillna("").to_dict(orient="records")
        except Exception as exc:
            logger.error("Error al leer historial: %s", exc)
            return []

    def load_recent(self, n: int = 10) -> list[dict]:
        """Retorna las últimas predicciones del historial.

        Args:
            n (int, optional): Cantidad de registros a retornar.

        Returns:
            list[dict]: Últimos `n` registros.
        """
        return self.load_all()[:n]

    def count(self) -> int:
        """Cuenta el total de predicciones almacenadas.

        Returns:
            int: Número total de registros.
        """
        return len(self.load_all())

    def clear(self) -> None:
        """Borra todo el historial.

        Returns:
            None: Reescribe el archivo con solo cabeceras.
        """
        with open(self._path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORIAL_COLS)
            writer.writeheader()
        logger.info("Historial de predicciones borrado.")
