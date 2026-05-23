"""
Pipeline de Predicción — Módulo central de inferencia
Carga los pipelines serializados y expone funciones limpias para:
  - Predicción de resultado de partido (modelo supervisado)
  - Asignación de clúster a un estadio/partido (modelo no supervisado)
  - Predicción batch sobre un CSV nuevo

Uso programático (desde Flask u otro módulo):
    from pipelines.predict import PredictionPipeline
    pp = PredictionPipeline()
    result = pp.predict_match(stadium="Maracana", city="Rio De Janeiro", ...)

Uso CLI:
    python predict.py --stadium "Maracana" --city "Rio De Janeiro" \
        --home "Brazil" --away "Germany" --attendance 70000 --year 2014
"""

import argparse
import json
import os
import sys
import warnings
from typing import Optional

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import (
    CLUSTERING_META_PATH,
    CLUSTERING_PIPELINE_PATH,
    DEFAULT_ATTENDANCE,
    DEFAULT_DATASET_PATH,
    DEFAULT_YEAR,
    SUPERVISED_META_PATH,
    SUPERVISED_PIPELINE_PATH,
)

from utils.data_utils import (
    FEATURE_COLS_SUPERVISED,
    FEATURE_COLS_CLUSTERING,
    NUMERIC_COLS,
    TARGET_COL,
    load_and_clean,
)

warnings.filterwarnings("ignore")

# ─── Rutas de modelos ─────────────────────────────────────────────────────────
SUPERVISED_PATH = SUPERVISED_PIPELINE_PATH
CLUSTERING_PATH = CLUSTERING_PIPELINE_PATH


class PredictionPipeline:
    """Capa única de inferencia para los modelos supervisado y de clustering.

    Args:
        supervised_path (str): Ruta al pipeline supervisado serializado.
        clustering_path (str): Ruta al pipeline de clustering serializado.
        dataset_path (Optional[str]): Ruta al CSV histórico opcional.
    """

    def __init__(self,
                 supervised_path: str = SUPERVISED_PATH,
                 clustering_path: str = CLUSTERING_PATH,
                 dataset_path: Optional[str] = None):
        """Carga los modelos serializados y, si existe, el dataset histórico.

        Args:
            supervised_path (str): Ruta al pickle del pipeline supervisado.
            clustering_path (str): Ruta al pickle del pipeline de clustering.
            dataset_path (Optional[str]): Ruta al CSV original para agregados.

        Raises:
            FileNotFoundError: Si alguno de los pipelines requeridos no existe.
        """
        self._supervised_pipeline = None
        self._clustering_pipeline = None
        self._supervised_meta = None
        self._clustering_meta = None
        self._stadium_stats = None       # DataFrame con stats agregadas por estadio
        self._dataset_df = None
        self._team_stats = None          # DataFrame/Series con stats por equipo
        self._head_to_head = None        # DataFrame con head-to-head por pareja

        self._load_supervised(supervised_path)
        self._load_clustering(clustering_path)

        if dataset_path and os.path.exists(dataset_path):
            self._load_dataset_stats(dataset_path)

    # ─── Carga de modelos ────────────────────────────────────────────────────
    def _load_supervised(self, path: str) -> None:
        """Carga el pipeline supervisado desde disco.

        Args:
            path (str): Ruta al `.pkl` del modelo supervisado.

        Returns:
            None: Guarda el pipeline y sus metadatos en memoria.

        Raises:
            FileNotFoundError: Si el archivo no existe.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No se encontró el pipeline supervisado en: {path}\n"
                "Ejecuta primero: python pipelines/train_supervised.py --data <csv>"
            )
        self._supervised_pipeline = joblib.load(path)
        meta_path = path.replace(".pkl", "_meta.json").replace(
            "supervised_pipeline", "supervised_meta"
        )
        alt_meta = SUPERVISED_META_PATH
        for mp in [meta_path, alt_meta]:
            if os.path.exists(mp):
                with open(mp, "r", encoding="utf-8") as f:
                    self._supervised_meta = json.load(f)
                break

    def _load_clustering(self, path: str) -> None:
        """Carga el pipeline de clustering desde disco.

        Args:
            path (str): Ruta al `.pkl` del modelo de clustering.

        Returns:
            None: Guarda el pipeline y sus metadatos en memoria.

        Raises:
            FileNotFoundError: Si el archivo no existe.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No se encontró el pipeline de clustering en: {path}\n"
                "Ejecuta primero: python pipelines/train_clustering.py --data <csv>"
            )
        self._clustering_pipeline = joblib.load(path)
        meta_path = CLUSTERING_META_PATH
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self._clustering_meta = json.load(f)

    def _load_dataset_stats(self, csv_path: str) -> None:
        """Carga las estadísticas históricas por estadio y por equipo.

        Args:
            csv_path (str): Ruta al CSV histórico.

        Returns:
            None: Actualiza los caches internos de estadísticas.
        """
        df = load_and_clean(csv_path)
        self._dataset_df = df

        # Estadísticas por estadio (para clustering/compatibilidad)
        self._stadium_stats = df.groupby("Stadium").agg(
            stadium_home_win_rate=("result", lambda x: (x == "win").mean()),
            stadium_avg_goals=("Home Team Goals",
                               lambda x: x.mean() + df.loc[x.index, "Away Team Goals"].mean()),
            stadium_avg_attendance=("Attendance", "mean"),
        ).reset_index()

        # Estadísticas por equipo (neutras)
        home = df[["Home Team Name", "Home Team Goals", "Away Team Goals"]].copy()
        home.columns = ["team", "goals_scored", "goals_conceded"]
        away = df[["Away Team Name", "Away Team Goals", "Home Team Goals"]].copy()
        away.columns = ["team", "goals_scored", "goals_conceded"]
        all_matches = pd.concat([home, away], ignore_index=True)
        # Win-rate por equipo basado en resultados (usar columnas existentes de df si están presentes)
        # Construir winner por fila para contar wins
        winners = pd.Series(
            np.where(
                df["Home Team Goals"] > df["Away Team Goals"],
                df["Home Team Name"],
                np.where(df["Home Team Goals"] < df["Away Team Goals"], df["Away Team Name"], "Draw")
            )
        )
        df_local = df.copy()
        df_local["winner_name"] = winners

        home_w = df_local[df_local["winner_name"] != "Draw"]["Home Team Name"].value_counts()
        away_w = df_local[df_local["winner_name"] != "Draw"]["Away Team Name"].value_counts()
        win_counts = home_w.add(away_w, fill_value=0)

        goals_scored = all_matches.groupby("team")["goals_scored"].mean()
        goals_conceded = all_matches.groupby("team")["goals_conceded"].mean()
        win_rate = (win_counts / all_matches.groupby("team")["goals_scored"].count()).fillna(0.0)

        team_stats = pd.DataFrame({
            "team": goals_scored.index,
            "team_win_rate": win_rate.reindex(goals_scored.index).fillna(0.5).values,
            "team_avg_goals_scored": goals_scored.values,
            "team_avg_goals_conceded": goals_conceded.values,
        }).set_index("team")

        self._team_stats = team_stats

        # ── FIX: Head-to-head con victorias históricas TOTALES por pareja ────
        # Para predicción en producción (partido nuevo), se usan TODAS las
        # victorias históricas conocidas, ya que el partido a predecir no
        # está en el dataset. No hay leakage en este contexto.
        df_pairs = df.copy()
        df_pairs["pair_key"] = df_pairs.apply(
            lambda r: " | ".join(sorted([r["Home Team Name"], r["Away Team Name"]])), axis=1
        )
        df_pairs["winner_name"] = winners
        df_pairs["team_a"] = df_pairs.apply(
            lambda r: sorted([r["Home Team Name"], r["Away Team Name"]])[0], axis=1
        )
        df_pairs["winner_is_team_a"] = (df_pairs["winner_name"] == df_pairs["team_a"]).astype(int)

        h2h_a = df_pairs.groupby("pair_key")["winner_is_team_a"].sum()
        h2h_b = df_pairs.groupby("pair_key").apply(
            lambda g: (1 - g["winner_is_team_a"]).sum()
        )
        self._head_to_head = pd.DataFrame({
            "h2h_a_wins": h2h_a,
            "h2h_b_wins": h2h_b,
        })

    # ─── Helpers ─────────────────────────────────────────────────────────────
    def _get_stadium_stats_for(self, stadium: str) -> dict:
        """Obtiene las estadísticas históricas de un estadio.

        Args:
            stadium (str): Nombre del estadio a consultar.

        Returns:
            dict: Estadísticas agregadas o valores neutros por defecto.
        """
        if self._stadium_stats is not None:
            row = self._stadium_stats[
                self._stadium_stats["Stadium"].str.lower() == stadium.lower()
            ]
            if not row.empty:
                return {
                    "stadium_home_win_rate": float(row["stadium_home_win_rate"].iloc[0]),
                    "stadium_avg_goals": float(row["stadium_avg_goals"].iloc[0]),
                    "stadium_avg_attendance": float(row["stadium_avg_attendance"].iloc[0]),
                }

        # Fallback: valores neutros sin sesgo de localía
        return {
            "stadium_home_win_rate": 0.50,   # neutro: sin ventaja de local
            "stadium_avg_goals": 2.8,
            "stadium_avg_attendance": 47000.0,
        }

    def _get_team_stats_for(self, team: str) -> dict:
        """Obtiene el perfil histórico de un equipo.

        Args:
            team (str): Nombre del equipo.

        Returns:
            dict: Perfil histórico del equipo o valores neutros.
        """
        defaults = {
            "team_win_rate": 0.5,
            "team_avg_goals_scored": 1.4,
            "team_avg_goals_conceded": 1.4,
        }
        if self._team_stats is None:
            return {"win_rate": defaults["team_win_rate"],
                    "avg_goals_scored": defaults["team_avg_goals_scored"],
                    "avg_goals_conceded": defaults["team_avg_goals_conceded"]}

        # buscar por coincidencia case-insensitive en el índice
        idx = [i for i in self._team_stats.index if i.lower() == team.lower()]
        if idx:
            row = self._team_stats.loc[idx[0]]
            return {
                "win_rate": float(row.get("team_win_rate", defaults["team_win_rate"])),
                "avg_goals_scored": float(row.get("team_avg_goals_scored", defaults["team_avg_goals_scored"])),
                "avg_goals_conceded": float(row.get("team_avg_goals_conceded", defaults["team_avg_goals_conceded"])),
            }
        return {"win_rate": defaults["team_win_rate"],
                "avg_goals_scored": defaults["team_avg_goals_scored"],
                "avg_goals_conceded": defaults["team_avg_goals_conceded"]}

    def _get_head_to_head(self, home_team: str, away_team: str) -> tuple[int, int]:
        """Devuelve las victorias históricas de la pareja de equipos.

        Args:
            home_team (str): Equipo local.
            away_team (str): Equipo visitante.

        Returns:
            tuple[int, int]: Victorias de team_a y team_b en el historial.
        """
        if self._head_to_head is None:
            return 0, 0
        pair_key = " | ".join(sorted([home_team, away_team]))
        if pair_key in self._head_to_head.index:
            row = self._head_to_head.loc[pair_key]
            return int(row["h2h_a_wins"]), int(row["h2h_b_wins"])
        return 0, 0

    def _build_supervised_input(self,
                                 stadium: str,
                                 city: str,
                                 home_team: str,
                                 away_team: str,
                                 attendance: float,
                                 year: int) -> pd.DataFrame:
        """Construye el DataFrame de entrada para el modelo supervisado.

        Args:
            stadium (str): Estadio del partido.
            city (str): Ciudad del partido.
            home_team (str): Equipo local.
            away_team (str): Equipo visitante.
            attendance (float): Asistencia esperada.
            year (int): Año del partido.

        Returns:
            pd.DataFrame: Una fila con las features esperadas por el pipeline.
        """
        # Neutralizar la posición: asignar team_a/team_b por orden alfabético
        t_a, t_b = sorted([home_team.strip().title(), away_team.strip().title()])

        a_stats = self._get_team_stats_for(t_a)
        b_stats = self._get_team_stats_for(t_b)

        # FIX: obtener ambos valores H2H (sin leakage; partido nuevo no está en historial)
        h2h_a_wins, h2h_b_wins = self._get_head_to_head(
            home_team.strip().title(), away_team.strip().title()
        )

        data = {
            "team_a_win_rate": [a_stats["win_rate"]],
            "team_b_win_rate": [b_stats["win_rate"]],
            "team_a_avg_goals_scored": [a_stats["avg_goals_scored"]],
            "team_b_avg_goals_scored": [b_stats["avg_goals_scored"]],
            "team_a_avg_goals_conceded": [a_stats["avg_goals_conceded"]],
            "team_b_avg_goals_conceded": [b_stats["avg_goals_conceded"]],
            "head_to_head_a_wins": [h2h_a_wins],
            "head_to_head_b_wins": [h2h_b_wins],   # FIX: feature espejo
            "Attendance": [float(attendance)],
            "Year": [int(year)],
        }

        available = getattr(self._supervised_pipeline, "input_features_", list(data.keys()))
        # Solo incluir columnas que el modelo entrenado conoce
        filtered = {k: v for k, v in data.items() if k in available}
        return pd.DataFrame(filtered)[available]

    # ─── Predicción supervisada ───────────────────────────────────────────────
    def predict_match(self,
                      stadium: str,
                      city: str,
                      home_team: str,
                      away_team: str,
                      attendance: float,
                      year: int = 2026) -> dict:
        """Predice el resultado de un partido desde la perspectiva del local.

        Args:
            stadium (str): Estadio del partido.
            city (str): Ciudad del partido.
            home_team (str): Equipo local.
            away_team (str): Equipo visitante.
            attendance (float): Asistencia esperada.
            year (int, optional): Año del partido. Por defecto 2026.

        Returns:
            dict: Predicción, probabilidades, confianza e interpretación.
        """
        X_input = self._build_supervised_input(
            stadium, city, home_team, away_team, attendance, year
        )

        # Predicción (clases internas: team_a / team_b / draw)
        y_encoded = self._supervised_pipeline.predict(X_input)[0]
        label_enc = self._supervised_pipeline.label_encoder_
        raw_prediction = label_enc.inverse_transform([y_encoded])[0]

        # Probabilidades internas (team_a / team_b / draw)
        y_proba = self._supervised_pipeline.predict_proba(X_input)[0]
        classes = label_enc.classes_
        raw_probs = {cls: float(prob) for cls, prob in zip(classes, y_proba)}

        # ── FIX: remapear team_a/team_b → win/loss desde perspectiva home ────
        # team_a es el primero alfabéticamente; si home_team == team_a,
        # entonces team_a gana = home gana = "win".
        t_a, t_b = sorted([home_team.strip().title(), away_team.strip().title()])
        home_normalized = home_team.strip().title()

        prob_team_a = raw_probs.get("team_a", 0.0)
        prob_team_b = raw_probs.get("team_b", 0.0)
        prob_draw   = raw_probs.get("draw", 0.0)

        if home_normalized == t_a:
            # home es team_a
            probabilities = {
                "win":  round(prob_team_a, 4),
                "draw": round(prob_draw,   4),
                "loss": round(prob_team_b, 4),
            }
            if raw_prediction == "team_a":
                prediction = "win"
            elif raw_prediction == "team_b":
                prediction = "loss"
            else:
                prediction = "draw"
        else:
            # home es team_b
            probabilities = {
                "win":  round(prob_team_b, 4),
                "draw": round(prob_draw,   4),
                "loss": round(prob_team_a, 4),
            }
            if raw_prediction == "team_b":
                prediction = "win"
            elif raw_prediction == "team_a":
                prediction = "loss"
            else:
                prediction = "draw"

        confidence = round(float(max(y_proba)), 4)

        # Interpretación legible
        home_name = home_team.strip().title()
        away_name = away_team.strip().title()
        if prediction == "win":
            interpretation = f"{home_name} gana"
        elif prediction == "loss":
            interpretation = f"{away_name} gana"
        else:
            interpretation = "Empate"

        return {
            "prediction": prediction,
            "probabilities": probabilities,
            "confidence": confidence,
            "interpretation": interpretation,
            "input": {
                "stadium": stadium,
                "city": city,
                "home_team": home_team,
                "away_team": away_team,
                "attendance": attendance,
                "year": year,
            },
        }

    # ─── Predicción de clúster ────────────────────────────────────────────────
    def predict_cluster(self,
                        stadium: str,
                        attendance: float,
                        home_goals_avg: Optional[float] = None,
                        away_goals_avg: Optional[float] = None) -> dict:
        """Asigna un estadio o partido a su clúster.

        Args:
            stadium (str): Estadio a clasificar.
            attendance (float): Asistencia esperada.
            home_goals_avg (Optional[float], optional): Promedio de goles local.
            away_goals_avg (Optional[float], optional): Promedio de goles visitante.

        Returns:
            dict: Identificador del clúster, etiqueta y perfil interpretativo.
        """
        cl_pipeline = self._clustering_pipeline
        features = cl_pipeline.input_features_

        # Obtener estadísticas del estadio
        stats = self._get_stadium_stats_for(stadium)
        dataset_df = self._dataset_df

        # Calcular stats de clustering para el estadio
        if dataset_df is not None:
            stadium_row = dataset_df[
                dataset_df["Stadium"].str.lower() == stadium.lower()
            ]
            if not stadium_row.empty:
                avg_home = float(stadium_row["Home Team Goals"].mean())
                avg_away = float(stadium_row["Away Team Goals"].mean())
                avg_att_norm = float(stadium_row["stadium_avg_attendance_norm"].iloc[0])
                avg_win_rate = float(stadium_row["stadium_home_win_rate"].iloc[0])
                avg_goal_diff = float((stadium_row["Home Team Goals"] - stadium_row["Away Team Goals"]).mean())
            else:
                avg_home = home_goals_avg or 1.4
                avg_away = away_goals_avg or 1.4
                avg_att_norm = 0.5
                avg_win_rate = 0.45
                avg_goal_diff = 0.0
        else:
            avg_home = home_goals_avg or 1.4
            avg_away = away_goals_avg or 1.4
            avg_att_norm = 0.5
            avg_win_rate = 0.45
            avg_goal_diff = 0.0

        input_data = {
            "stadium_avg_home_goals": [avg_home],
            "stadium_avg_away_goals": [avg_away],
            "stadium_avg_attendance_norm": [avg_att_norm],
            "stadium_home_win_rate": [avg_win_rate],
            "stadium_avg_goal_diff": [avg_goal_diff],
        }
        X_input = pd.DataFrame(input_data)[features].values

        cluster_id = int(cl_pipeline.predict(X_input)[0])

        # Obtener perfil del clúster desde meta
        profile = {}
        label = f"Clúster {cluster_id}"
        if self._clustering_meta:
            for p in self._clustering_meta.get("cluster_profiles", []):
                if p["cluster_id"] == cluster_id:
                    profile = p
                    label = p.get("label", label)
                    break

        return {
            "cluster_id": cluster_id,
            "cluster_label": label,
            "profile": profile,
            "stadium": stadium,
        }

    # ─── Predicción batch ─────────────────────────────────────────────────────
    def predict_batch(self, csv_path: str, output_path: Optional[str] = None) -> pd.DataFrame:
        """Aplica el modelo supervisado a un CSV con múltiples partidos.

        Args:
            csv_path (str): CSV con partidos nuevos.
            output_path (Optional[str], optional): Ruta para guardar el resultado.

        Returns:
            pd.DataFrame: DataFrame original con columnas de predicción añadidas.
        """
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()

        results = []
        for _, row in df.iterrows():
            try:
                pred = self.predict_match(
                    stadium=str(row.get("Stadium", "")),
                    city=str(row.get("City", "")),
                    home_team=str(row.get("Home Team Name", "")),
                    away_team=str(row.get("Away Team Name", "")),
                    attendance=float(row.get("Attendance", 50000)),
                    year=int(row.get("Year", 2026)),
                )
                results.append({
                    "prediction": pred["prediction"],
                    "interpretation": pred["interpretation"],
                    "confidence": pred["confidence"],
                    # FIX: ahora sí existen las claves "win"/"draw"/"loss"
                    "prob_win":  pred["probabilities"].get("win",  0),
                    "prob_draw": pred["probabilities"].get("draw", 0),
                    "prob_loss": pred["probabilities"].get("loss", 0),
                })
            except Exception as e:
                results.append({
                    "prediction": "error",
                    "interpretation": str(e),
                    "confidence": 0.0,
                    "prob_win": 0.0,
                    "prob_draw": 0.0,
                    "prob_loss": 0.0,
                })

        results_df = pd.DataFrame(results)
        output_df = pd.concat([df.reset_index(drop=True), results_df], axis=1)

        if output_path:
            output_df.to_csv(output_path, index=False)
            print(f"Resultados guardados en: {output_path}")

        return output_df

    # ─── Info de modelos ──────────────────────────────────────────────────────
    @property
    def supervised_meta(self) -> dict:
        return self._supervised_meta or {}

    @property
    def clustering_meta(self) -> dict:
        return self._clustering_meta or {}

    def summary(self) -> str:
        """Devuelve un resumen textual de los modelos cargados.

        Returns:
            str: Resumen en formato de texto para consola.
        """
        lines = ["═" * 50, "  RESUMEN DE MODELOS CARGADOS", "═" * 50]

        sm = self.supervised_meta
        if sm:
            lines += [
                "\n  Modelo Supervisado (Random Forest)",
                f"  Features:      {len(sm.get('features', []))}",
                f"  Accuracy:      {sm.get('train_accuracy', 'N/A')}",
                f"  F1-macro (CV): {sm.get('cv_f1_macro_mean', 'N/A')} ± {sm.get('cv_f1_macro_std', 'N/A')}",
                f"  Clases:        {sm.get('classes', [])}",
            ]

        cm = self.clustering_meta
        if cm:
            lines += [
                "\n  Modelo No Supervisado (K-Means)",
                f"  K óptimo:      {cm.get('k_optimal', 'N/A')}",
                f"  Silhouette:    {cm.get('silhouette_score', 'N/A')}",
                f"  Inercia:       {cm.get('inertia', 'N/A')}",
                f"  Features:      {len(cm.get('features', []))}",
            ]

        lines.append("═" * 50)
        return "\n".join(lines)


# ─── CLI ──────────────────────────────────────────────────────────────────────
def main() -> None:
    """Ejecuta la interfaz de línea de comandos del módulo de predicción.

    Returns:
        None: Imprime resultados en consola y, si corresponde, escribe un CSV.
    """
    parser = argparse.ArgumentParser(
        description="Realiza predicciones usando los pipelines entrenados."
    )
    subparsers = parser.add_subparsers(dest="command")

    # Subcomando: predicción individual
    match_parser = subparsers.add_parser("match", help="Predice resultado de un partido")
    match_parser.add_argument("--stadium",    required=True)
    match_parser.add_argument("--city",       required=True)
    match_parser.add_argument("--home",       required=True, dest="home_team")
    match_parser.add_argument("--away",       required=True, dest="away_team")
    match_parser.add_argument("--attendance", type=float, required=True)
    match_parser.add_argument("--year",       type=int, default=DEFAULT_YEAR)
    match_parser.add_argument("--data",       default=DEFAULT_DATASET_PATH,
                               help="CSV histórico para stats de estadio")

    # Subcomando: clustering
    cluster_parser = subparsers.add_parser("cluster", help="Asigna un estadio a su clúster")
    cluster_parser.add_argument("--stadium",    required=True)
    cluster_parser.add_argument("--attendance", type=float, default=DEFAULT_ATTENDANCE)
    cluster_parser.add_argument("--data",       default=DEFAULT_DATASET_PATH)

    # Subcomando: batch
    batch_parser = subparsers.add_parser("batch", help="Predicciones batch desde CSV")
    batch_parser.add_argument("--input",  required=True)
    batch_parser.add_argument("--output", default=None)
    batch_parser.add_argument("--data",   default=DEFAULT_DATASET_PATH)

    # Subcomando: info
    info_parser = subparsers.add_parser("info", help="Muestra resumen de los modelos")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    print("\n" + "═" * 60)
    print("  WORLDCUP ML — PREDICCIÓN E INFERENCIA")
    print("═" * 60)

    # Cargar pipeline de predicción
    dataset_path = getattr(args, "data", None)
    pp = PredictionPipeline(dataset_path=dataset_path)

    if args.command == "info":
        print(pp.summary())
        print("\n✓ Consulta de información completada correctamente.")

    elif args.command == "match":
        result = pp.predict_match(
            stadium=args.stadium,
            city=args.city,
            home_team=args.home_team,
            away_team=args.away_team,
            attendance=args.attendance,
            year=args.year,
        )
        print("\n" + "─" * 40)
        print(f"  Predicción: {result['interpretation']}")
        print(f"  Confianza:  {result['confidence']:.1%}")
        print("\n  Probabilidades:")
        for cls, prob in sorted(result["probabilities"].items(),
                                key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 30)
            print(f"    {cls:5s}: {prob:.1%}  {bar}")
        print("─" * 40)
        print("\n✓ Predicción de partido completada correctamente.")

    elif args.command == "cluster":
        result = pp.predict_cluster(
            stadium=args.stadium,
            attendance=args.attendance,
        )
        print("\n" + "─" * 40)
        print(f"  Estadio:  {result['stadium']}")
        print(f"  Clúster:  {result['cluster_id']}")
        print(f"  Perfil:   {result['cluster_label']}")
        print("─" * 40)
        print("\n✓ Asignación de clúster completada correctamente.")

    elif args.command == "batch":
        out_df = pp.predict_batch(args.input, args.output)
        print(out_df[["Home Team Name", "Away Team Name",
                      "prediction", "confidence"]].to_string(index=False))
        if args.output:
            print(f"\n✓ Resultados guardados en: {args.output}")
        else:
            print("\n✓ Predicción batch completada correctamente.")


if __name__ == "__main__":
    main()