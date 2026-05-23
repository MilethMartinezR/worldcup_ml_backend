"""
Capa de Dominio — Entidades del modelo de negocio
WorldCup ML · UPTC
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Partido:
    """Representa un partido usado como entrada para los modelos.

    Args:
        stadium (str): Nombre del estadio.
        city (str): Ciudad donde se juega el partido.
        home_team (str): Nombre del equipo local.
        away_team (str): Nombre del equipo visitante.
        attendance (float): Asistencia esperada o registrada.
        year (int, optional): Año del partido. Por defecto 2026.
    """
    stadium: str
    city: str
    home_team: str
    away_team: str
    attendance: float
    year: int = 2026

    def validate(self) -> list[str]:
        """Valida los datos del partido.

        Returns:
            list[str]: Lista de errores de validación. Si está vacía, la entidad es válida.
        """
        errors = []
        if not self.stadium or not self.stadium.strip():
            errors.append("El estadio es requerido.")
        if not self.city or not self.city.strip():
            errors.append("La ciudad es requerida.")
        if not self.home_team or not self.home_team.strip():
            errors.append("El equipo local es requerido.")
        if not self.away_team or not self.away_team.strip():
            errors.append("El equipo visitante es requerido.")
        if self.attendance <= 0:
            errors.append("La asistencia debe ser mayor a 0.")
        if self.year < 1930 or self.year > 2100:
            errors.append("El año debe estar entre 1930 y 2100.")
        if self.home_team.strip().lower() == self.away_team.strip().lower():
            errors.append("Los equipos local y visitante no pueden ser iguales.")
        return errors


@dataclass
class PrediccionResultado:
    """Contiene la salida de una predicción supervisada.

    Args:
        partido (Partido): Partido evaluado.
        prediction (str): Etiqueta predicha: win, draw o loss.
        confidence (float): Confianza de la clase predicha.
        probabilities (dict): Probabilidades por clase.
        interpretation (str): Texto legible para el usuario.
        cluster_id (Optional[int], optional): Clúster asociado si existe.
        cluster_label (Optional[str], optional): Nombre descriptivo del clúster.
    """
    partido: Partido
    prediction: str           # win / draw / loss
    confidence: float
    probabilities: dict
    interpretation: str
    cluster_id: Optional[int] = None
    cluster_label: Optional[str] = None


@dataclass
class PerfilCluster:
    """Resume el comportamiento de un clúster K-Means.

    Args:
        cluster_id (int): Identificador numérico del clúster.
        label (str): Etiqueta descriptiva del clúster.
        n_matches (int): Número de partidos asociados.
        result_distribution (dict): Distribución de win/draw/loss.
        feature_stats (dict): Estadísticas resumidas de las variables.
        top_stadiums (list): Estadios más representativos del grupo.
    """
    cluster_id: int
    label: str
    n_matches: int
    result_distribution: dict
    feature_stats: dict
    top_stadiums: list


@dataclass
class MetricasModelo:
    """Agrupa las métricas del modelo supervisado.

    Args:
        train_accuracy (float): Accuracy sobre el conjunto de entrenamiento.
        train_f1_macro (float): F1 macro sobre entrenamiento.
        cv_f1_macro_mean (float): Media del F1 macro en validación cruzada.
        cv_f1_macro_std (float): Desviación estándar del F1 macro en CV.
        confusion_matrix (list): Matriz de confusión serializada.
        classification_report (dict): Reporte de clasificación serializado.
        feature_importances (dict): Importancia de variables.
        classes (list): Clases del target.
        n_samples (int): Número de muestras usadas.
        class_distribution (dict): Distribución de clases.
    """
    train_accuracy: float
    train_f1_macro: float
    cv_f1_macro_mean: float
    cv_f1_macro_std: float
    confusion_matrix: list
    classification_report: dict
    feature_importances: dict
    classes: list
    n_samples: int
    class_distribution: dict


@dataclass
class MetricasClustering:
    """Agrupa las métricas del modelo de clustering.

    Args:
        k_optimal (int): Número óptimo de clústeres.
        silhouette_score (float): Puntaje de silueta final.
        inertia (float): Inercia final del K-Means.
        k_analysis (dict): Evaluación de k por codo y silueta.
        cluster_profiles (list): Perfiles interpretables por clúster.
        centroids (dict): Centroides en el espacio original.
        n_samples (int): Número de estadios usados.
    """
    k_optimal: int
    silhouette_score: float
    inertia: float
    k_analysis: dict
    cluster_profiles: list
    centroids: dict
    n_samples: int
