"""
Capa de Aplicación — Servicios de aplicación
Orquestan las operaciones de negocio sin contener lógica de ML directamente.
WorldCup ML · UPTC
"""

import logging
from datetime import datetime
from typing import Optional

from config import SUPERVISED_PIPELINE_PATH

from app.domain.entities import Partido
from app.domain.ml_services import PrediccionML, ClusteringML, EDAService
from app.persistence.repositories import (
    DatasetRepository, ModelRepository, ResultadosRepository
)

logger = logging.getLogger(__name__)


# ─── Contenedor de servicios (inicialización lazy) ────────────────────────────
class ServiceContainer:
    """Mantiene instancias únicas de los servicios de dominio.

    Este contenedor evita recargar modelos y datasets en cada request.
    """

    _prediccion_ml:  Optional[PrediccionML]  = None
    _clustering_ml:  Optional[ClusteringML]  = None
    _eda_service:    Optional[EDAService]    = None
    _resultados_repo: Optional[ResultadosRepository] = None
    _initialized: bool = False

    @classmethod
    def initialize(cls) -> None:
        """Inicializa los servicios compartidos de la aplicación.

        Returns:
            None: Carga en memoria repositorios y servicios de dominio.
        """
        if cls._initialized:
            return

        logger.info("Inicializando ServiceContainer...")

        # Repositorio de historial (siempre disponible)
        cls._resultados_repo = ResultadosRepository()

        # Pipeline de predicción (requiere .pkl)
        if ModelRepository.supervised_available():
            try:
                pipeline = ModelRepository.load_supervised()
                cls._prediccion_ml = PrediccionML(pipeline)
            except Exception as exc:
                logger.warning("No se pudo cargar pipeline supervisado: %s", exc)

        # Pipeline de clustering (requiere .pkl)
        if ModelRepository.clustering_available():
            try:
                pipeline = ModelRepository.load_clustering()
                cls._clustering_ml = ClusteringML(pipeline)
            except Exception as exc:
                logger.warning("No se pudo cargar pipeline clustering: %s", exc)

        # EDA (requiere dataset)
        if DatasetRepository.is_available():
            try:
                df = DatasetRepository.load()
                cls._eda_service = EDAService(df)
            except Exception as exc:
                logger.warning("No se pudo cargar EDA service: %s", exc)

        cls._initialized = True
        logger.info("ServiceContainer listo.")

    @classmethod
    def prediccion_ml(cls) -> Optional[PrediccionML]:
        return cls._prediccion_ml

    @classmethod
    def clustering_ml(cls) -> Optional[ClusteringML]:
        return cls._clustering_ml

    @classmethod
    def eda_service(cls) -> Optional[EDAService]:
        return cls._eda_service

    @classmethod
    def resultados_repo(cls) -> ResultadosRepository:
        if cls._resultados_repo is None:
            cls._resultados_repo = ResultadosRepository()
        return cls._resultados_repo

    @classmethod
    def reset(cls) -> None:
        cls._prediccion_ml = None
        cls._clustering_ml = None
        cls._eda_service = None
        cls._resultados_repo = None
        cls._initialized = False
        ModelRepository.invalidate_cache()
        DatasetRepository.invalidate_cache()


# ─── PrediccionService ────────────────────────────────────────────────────────
class PrediccionService:
        """Orquesta la predicción de resultados y su persistencia."""

    def predict(self,
                stadium: str,
                city: str,
                home_team: str,
                away_team: str,
                attendance: float,
                year: int) -> dict:
        """Realiza una predicción completa para un partido nuevo.

        Args:
            stadium (str): Estadio del partido.
            city (str): Ciudad del partido.
            home_team (str): Equipo local.
            away_team (str): Equipo visitante.
            attendance (float): Asistencia esperada.
            year (int): Año del partido.

        Returns:
            dict: Resultado, probabilidades, confianza, clúster e input normalizado.

        Raises:
            RuntimeError: Si el modelo supervisado no está disponible.
            ValueError: Si los datos de entrada no son válidos.
        """
        prediccion_ml = ServiceContainer.prediccion_ml()
        if prediccion_ml is None:
            raise RuntimeError(
                "El modelo supervisado no está disponible. "
                f"Asegúrate de que exista el archivo: {SUPERVISED_PIPELINE_PATH}"
            )

        partido = Partido(
            stadium=stadium.strip(),
            city=city.strip(),
            home_team=home_team.strip(),
            away_team=away_team.strip(),
            attendance=float(attendance),
            year=int(year),
        )

        # Predicción principal
        resultado = prediccion_ml.predict(partido)

        # Enriquecimiento con clúster
        cluster_info = {"cluster_id": None, "cluster_label": "No disponible"}
        clustering_ml = ServiceContainer.clustering_ml()
        if clustering_ml is not None:
            try:
                raw_cluster = clustering_ml.assign_cluster(partido)
                cluster_info = {
                    "cluster_id": raw_cluster.get("cluster_id"),
                    "cluster_label": raw_cluster.get("cluster_label", ""),
                    "cluster_profile": raw_cluster.get("profile", {}),
                }
            except Exception as exc:
                logger.warning("No se pudo obtener clúster: %s", exc)

        # Guardar en historial
        try:
            ServiceContainer.resultados_repo().save({
                "timestamp":     datetime.now().isoformat(),
                "stadium":       partido.stadium,
                "city":          partido.city,
                "home_team":     partido.home_team,
                "away_team":     partido.away_team,
                "attendance":    partido.attendance,
                "year":          partido.year,
                "prediction":    resultado.prediction,
                "confidence":    resultado.confidence,
                "prob_win":      resultado.probabilities.get("win", 0),
                "prob_draw":     resultado.probabilities.get("draw", 0),
                "prob_loss":     resultado.probabilities.get("loss", 0),
                "interpretation":resultado.interpretation,
            })
        except Exception as exc:
            logger.error("Error al guardar historial: %s", exc)

        return {
            "prediction":    resultado.prediction,
            "probabilities": resultado.probabilities,
            "confidence":    resultado.confidence,
            "interpretation":resultado.interpretation,
            "cluster":       cluster_info,
            "input": {
                "stadium":    partido.stadium,
                "city":       partido.city,
                "home_team":  partido.home_team,
                "away_team":  partido.away_team,
                "attendance": partido.attendance,
                "year":       partido.year,
            },
        }


# ─── EDAAppService ────────────────────────────────────────────────────────────
class EDAAppService:
    """Expone datos del EDA listos para visualización."""

    def get_general_stats(self) -> dict:
        """Obtiene estadísticas generales del dataset.

        Returns:
            dict: Conteos y agregados descriptivos.
        """
        eda = ServiceContainer.eda_service()
        if eda is None:
            return {"error": "Dataset no disponible."}
        return eda.general_stats()

    def get_goals_by_stadium(self, top_n: int = 15) -> list:
        """Obtiene los estadios con más goles promedio.

        Args:
            top_n (int, optional): Cantidad de estadios a retornar.

        Returns:
            list: Lista de registros serializables.
        """
        eda = ServiceContainer.eda_service()
        if eda is None:
            return []
        return eda.goals_by_stadium(top_n=top_n)

    def get_win_rate_by_city(self) -> list:
        eda = ServiceContainer.eda_service()
        if eda is None:
            return []
        return eda.win_rate_by_city()

    def get_attendance_vs_result(self) -> list:
        eda = ServiceContainer.eda_service()
        if eda is None:
            return []
        return eda.attendance_vs_result()

    def get_historical_evolution(self) -> list:
        eda = ServiceContainer.eda_service()
        if eda is None:
            return []
        return eda.historical_evolution()

    def get_top_teams(self, top_n: int = 10) -> list:
        eda = ServiceContainer.eda_service()
        if eda is None:
            return []
        return eda.top_teams(top_n=top_n)

    def get_correlation_attendance_goals(self) -> dict:
        eda = ServiceContainer.eda_service()
        if eda is None:
            return {}
        return eda.correlation_attendance_goals()

    def get_autocomplete_data(self) -> dict:
        eda = ServiceContainer.eda_service()
        if eda is None:
            return {"stadiums": [], "cities": [], "teams": []}
        return {
            "stadiums": eda.get_stadiums(),
            "cities":   eda.get_cities(),
            "teams":    eda.get_teams(),
        }


# ─── ClusterAppService ────────────────────────────────────────────────────────
class ClusterAppService:
    """Prepara los datos de clustering para visualización."""

    def get_all_profiles(self) -> list:
        """Retorna los perfiles interpretables de los clústeres.

        Returns:
            list: Perfiles serializables por clúster.
        """
        clustering_ml = ServiceContainer.clustering_ml()
        if clustering_ml is None:
            meta = ModelRepository.load_meta_clustering()
            return meta.get("cluster_profiles", [])
        profiles = clustering_ml.get_all_profiles()
        return [
            {
                "cluster_id":          p.cluster_id,
                "label":               p.label,
                "n_matches":           p.n_matches,
                "result_distribution": p.result_distribution,
                "feature_stats":       p.feature_stats,
                "top_stadiums":        p.top_stadiums,
            }
            for p in profiles
        ]

    def get_meta(self) -> dict:
        """Obtiene los metadatos persistidos del clustering.

        Returns:
            dict: Metadatos del modelo de clustering.
        """
        return ModelRepository.load_meta_clustering()

    def get_k_analysis(self) -> dict:
        """Retorna el análisis de selección de k.

        Returns:
            dict: Métricas de silueta y codo.
        """
        meta = ModelRepository.load_meta_clustering()
        return meta.get("k_analysis", {})


# ─── MetricasAppService ───────────────────────────────────────────────────────
class MetricasAppService:
    """Expone las métricas de evaluación de ambos modelos."""

    def get_supervised_metrics(self) -> dict:
        """Retorna las métricas persistidas del modelo supervisado.

        Returns:
            dict: Metadatos del modelo supervisado.
        """
        return ModelRepository.load_meta_supervised()

    def get_clustering_metrics(self) -> dict:
        """Retorna las métricas persistidas del clustering.

        Returns:
            dict: Metadatos del modelo de clustering.
        """
        return ModelRepository.load_meta_clustering()

    def get_system_status(self) -> dict:
        """Resume la disponibilidad de dataset, modelos e ისტორial.

        Returns:
            dict: Indicadores booleanos y conteo de predicciones.
        """
        return {
            "dataset_available":    DatasetRepository.is_available(),
            "supervised_available": ModelRepository.supervised_available(),
            "clustering_available": ModelRepository.clustering_available(),
            "history_count":        ServiceContainer.resultados_repo().count(),
        }


# ─── HistorialService ─────────────────────────────────────────────────────────
class HistorialService:
    """Acceso de aplicación al historial de predicciones."""

    def get_recent(self, n: int = 20) -> list:
        """Obtiene las predicciones más recientes.

        Args:
            n (int, optional): Número de registros a retornar.

        Returns:
            list: Predicciones recientes.
        """
        return ServiceContainer.resultados_repo().load_recent(n)

    def get_all(self) -> list:
        """Obtiene todo el historial de predicciones.

        Returns:
            list: Todas las predicciones guardadas.
        """
        return ServiceContainer.resultados_repo().load_all()

    def clear(self) -> None:
        """Limpia el historial persistido.

        Returns:
            None: El archivo queda vacío.
        """
        ServiceContainer.resultados_repo().clear()
