"""
Capa de Dominio — Servicios de Machine Learning
Encapsula toda la lógica de ML, independiente de Flask.
WorldCup ML · UPTC
"""

import json
import os
import sys
import logging
from typing import Optional

import numpy as np
import pandas as pd

from config import DEFAULT_RANDOM_STATE, EDA_SCATTER_SAMPLE_SIZE

# Asegurar que el ROOT del proyecto está en el path
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.domain.entities import (
    Partido, PrediccionResultado, PerfilCluster,
    MetricasModelo, MetricasClustering,
)

logger = logging.getLogger(__name__)


class PrediccionML:
    """Servicio de dominio para predicción supervisada.

    Args:
        pipeline: Pipeline serializado cargado desde `pipelines.predict`.
    """

    def __init__(self, pipeline):
        """Inicializa el servicio con un pipeline ya cargado."""
        self._pipeline = pipeline
        logger.info("PrediccionML inicializado.")

    def predict(self, partido: Partido) -> PrediccionResultado:
        """
        Ejecuta la predicción para un partido.

        Args:
            partido: Entidad Partido con los datos del encuentro.

        Returns:
            PrediccionResultado con predicción, probabilidades e interpretación.

        Raises:
            ValueError: Si los datos de entrada son inválidos.
            RuntimeError: Si la predicción falla.
        """
        errors = partido.validate()
        if errors:
            raise ValueError(" | ".join(errors))

        try:
            # Delegar al pipeline de predict.py
            raw = self._pipeline.predict_match(
                stadium=partido.stadium,
                city=partido.city,
                home_team=partido.home_team,
                away_team=partido.away_team,
                attendance=partido.attendance,
                year=partido.year,
            )
        except Exception as exc:
            logger.error("Error en PrediccionML.predict: %s", exc)
            raise RuntimeError(f"Error al ejecutar la predicción: {exc}") from exc

        return PrediccionResultado(
            partido=partido,
            prediction=raw["prediction"],
            confidence=raw["confidence"],
            probabilities=raw["probabilities"],
            interpretation=raw["interpretation"],
        )


class ClusteringML:
    """Servicio de dominio para asignación de clúster.

    Args:
        pipeline: Pipeline serializado de clustering.
    """

    def __init__(self, pipeline):
        """Inicializa el servicio con el pipeline de clustering cargado."""
        self._pipeline = pipeline
        logger.info("ClusteringML inicializado.")

    def assign_cluster(self, partido: Partido) -> dict:
        """Asigna un partido o estadio a su clúster K-Means.

        Args:
            partido (Partido): Partido a clasificar.

        Returns:
            dict: Clúster asignado, etiqueta descriptiva y perfil.
        """
        try:
            raw = self._pipeline.predict_cluster(
                stadium=partido.stadium,
                attendance=partido.attendance,
            )
        except Exception as exc:
            logger.warning("ClusteringML.assign_cluster falló: %s", exc)
            raw = {"cluster_id": -1, "cluster_label": "No disponible", "profile": {}}

        return raw

    def get_all_profiles(self) -> list[PerfilCluster]:
        """Retorna todos los perfiles de clústeres desde los metadatos.

        Returns:
            list[PerfilCluster]: Perfiles interpretables de cada clúster.
        """
        meta = self._pipeline.clustering_meta if hasattr(self._pipeline, "clustering_meta") else {}
        profiles = []
        for p in meta.get("cluster_profiles", []):
            profiles.append(PerfilCluster(
                cluster_id=p["cluster_id"],
                label=p.get("label", f"Clúster {p['cluster_id']}"),
                n_matches=p.get("n_matches", 0),
                result_distribution=p.get("result_distribution", {}),
                feature_stats=p.get("feature_stats", {}),
                top_stadiums=p.get("top_stadiums", []),
            ))
        return profiles


class EDAService:
    """Servicio de dominio para el análisis exploratorio de datos.

    Args:
        df (pd.DataFrame): Dataset histórico ya limpiado.
    """

    def __init__(self, df: pd.DataFrame):
        """Crea el servicio de EDA sobre una copia del dataset."""
        self._df = df.copy()
        logger.info("EDAService inicializado con %d registros.", len(df))

    # ── Estadísticas generales ──────────────────────────────────────────────
    def general_stats(self) -> dict:
        df = self._df
        return {
            "total_matches": int(len(df)),
            "total_stadiums": int(df["Stadium"].nunique()),
            "total_cities": int(df["City"].nunique()),
            "total_teams": int(
                pd.concat([df["Home Team Name"], df["Away Team Name"]]).nunique()
            ),
            "year_range": [int(df["Year"].min()), int(df["Year"].max())],
            "avg_attendance": round(float(df["Attendance"].mean()), 0),
            "avg_goals_per_match": round(
                float((df["Home Team Goals"] + df["Away Team Goals"]).mean()), 2
            ),
            "result_distribution": df["result"].value_counts().to_dict(),
        }

    # ── Goles por estadio (top N) ────────────────────────────────────────────
    def goals_by_stadium(self, top_n: int = 15) -> list[dict]:
        df = self._df.copy()
        df["total_goals"] = df["Home Team Goals"] + df["Away Team Goals"]
        agg = (
            df.groupby("Stadium")
            .agg(
                avg_goals=("total_goals", "mean"),
                avg_home=("Home Team Goals", "mean"),
                avg_away=("Away Team Goals", "mean"),
                total_matches=("total_goals", "count"),
            )
            .reset_index()
            .sort_values("avg_goals", ascending=False)
            .head(top_n)
        )
        return agg.round(3).to_dict(orient="records")

    # ── Tasa de victorias por ciudad ─────────────────────────────────────────
    def win_rate_by_city(self) -> list[dict]:
        df = self._df.copy()
        city_agg = (
            df.groupby("City")
            .agg(
                home_win_rate=("result", lambda x: (x == "win").mean()),
                draw_rate=("result", lambda x: (x == "draw").mean()),
                away_win_rate=("result", lambda x: (x == "loss").mean()),
                total_matches=("result", "count"),
            )
            .reset_index()
            .sort_values("home_win_rate", ascending=False)
        )
        return city_agg.round(4).to_dict(orient="records")

    # ── Asistencia vs resultado ──────────────────────────────────────────────
    def attendance_vs_result(self) -> dict:
        df = self._df.copy()
        grouped = df.groupby("result")["Attendance"].agg(
            ["mean", "median", "std", "min", "max"]
        ).reset_index()
        grouped.columns = ["result", "mean", "median", "std", "min", "max"]
        return grouped.round(0).to_dict(orient="records")

    # ── Evolución histórica ──────────────────────────────────────────────────
    def historical_evolution(self) -> list[dict]:
        df = self._df.copy()
        df["total_goals"] = df["Home Team Goals"] + df["Away Team Goals"]
        yearly = (
            df.groupby("Year")
            .agg(
                avg_goals=("total_goals", "mean"),
                avg_attendance=("Attendance", "mean"),
                total_matches=("total_goals", "count"),
                home_win_rate=("result", lambda x: (x == "win").mean()),
            )
            .reset_index()
            .sort_values("Year")
        )
        return yearly.round(3).to_dict(orient="records")

    # ── Top equipos por victorias ────────────────────────────────────────────
    def top_teams(self, top_n: int = 10) -> list[dict]:
        df = self._df.copy()
        wins = (
            df[df["result"] == "win"]["Home Team Name"]
            .value_counts()
            .reset_index()
        )
        wins.columns = ["team", "wins_as_home"]
        away_wins = (
            df[df["result"] == "loss"]["Away Team Name"]
            .value_counts()
            .reset_index()
        )
        away_wins.columns = ["team", "wins_as_away"]
        merged = wins.merge(away_wins, on="team", how="outer").fillna(0)
        merged["total_wins"] = merged["wins_as_home"] + merged["wins_as_away"]
        merged = merged.sort_values("total_wins", ascending=False).head(top_n)
        merged = merged.astype({"wins_as_home": int, "wins_as_away": int, "total_wins": int})
        return merged.to_dict(orient="records")

    # ── Correlación asistencia-goles ─────────────────────────────────────────
    def correlation_attendance_goals(self) -> dict:
        df = self._df.copy()
        df["total_goals"] = df["Home Team Goals"] + df["Away Team Goals"]
        corr = float(df["Attendance"].corr(df["total_goals"]))
        scatter_data = (
            df[["Attendance", "total_goals", "Stadium", "Year", "result"]]
            .dropna()
            .sample(min(EDA_SCATTER_SAMPLE_SIZE, len(df)), random_state=DEFAULT_RANDOM_STATE)
            .round(0)
            .to_dict(orient="records")
        )
        return {"correlation": round(corr, 4), "scatter": scatter_data}

    # ── Lista de estadios y equipos (para autocompletado) ────────────────────
    def get_stadiums(self) -> list[str]:
        return sorted(self._df["Stadium"].dropna().unique().tolist())

    def get_cities(self) -> list[str]:
        return sorted(self._df["City"].dropna().unique().tolist())

    def get_teams(self) -> list[str]:
        teams = pd.concat([
            self._df["Home Team Name"],
            self._df["Away Team Name"]
        ]).dropna().unique()
        return sorted(teams.tolist())
