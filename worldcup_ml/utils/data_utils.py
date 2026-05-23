"""
Utilidades compartidas de datos para los pipelines de ML.
WorldCup ML Project - UPTC
"""

import pandas as pd
import numpy as np

from config import DEFAULT_RANDOM_STATE

# ─── Columnas del dataset ────────────────────────────────────────────────────
RAW_COLS = [
    "Year", "Datetime", "Stage", "Stadium", "City",
    "Home Team Name", "Away Team Name",
    "Home Team Goals", "Away Team Goals",
    "Win conditions", "Attendance",
    "Half-time Home Goals", "Half-time Away Goals",
    "Referee", "Assistant 1", "Assistant 2",
    "RoundID", "MatchID",
    "Home Team Initials", "Away Team Initials",
]

# Columnas que se usan en los modelos (neutras a local/visitante)
# FIX: se añade head_to_head_b_wins para dar simetría al modelo
FEATURE_COLS_SUPERVISED = [
    "team_a_win_rate",
    "team_b_win_rate",
    "team_a_avg_goals_scored",
    "team_b_avg_goals_scored",
    "team_a_avg_goals_conceded",
    "team_b_avg_goals_conceded",
    "head_to_head_a_wins",
    "head_to_head_b_wins",   # FIX: feature espejo para balancear team_a vs team_b
    "Attendance",
    "Year",
]

FEATURE_COLS_CLUSTERING = [
    "stadium_avg_home_goals", "stadium_avg_away_goals",
    "stadium_avg_attendance_norm", "stadium_home_win_rate",
    "stadium_avg_goal_diff",
]

TARGET_COL = "result"          # win / draw / loss (perspectiva Home Team)
CATEGORICAL_COLS = []
NUMERIC_COLS = list(FEATURE_COLS_SUPERVISED)

# ─── Función de carga y limpieza base ────────────────────────────────────────
def load_and_clean(csv_path: str) -> pd.DataFrame:
    """
    Carga WorldCupMatches.csv y aplica limpieza base:
      - Elimina filas con nulos en columnas críticas
      - Normaliza nombres de equipos y estadios
      - Convierte Attendance a numérico
      - Crea la variable objetivo 'result'
      - Crea features derivadas por estadio
    """
    df = pd.read_csv(csv_path)

    # ── 1. Renombrar columnas con espacios para facilitar acceso ──────────────
    df.columns = df.columns.str.strip()

    # ── 2. Dropear filas sin información crítica ──────────────────────────────
    critical = ["Stadium", "City", "Home Team Name", "Away Team Name",
                "Home Team Goals", "Away Team Goals"]
    df = df.dropna(subset=critical).copy()

    # ── 3. Normalizar strings ─────────────────────────────────────────────────
    str_cols = ["Stadium", "City", "Home Team Name", "Away Team Name"]
    for col in str_cols:
        df[col] = (df[col]
                   .astype(str)
                   .str.strip()
                   .str.title()
                   .str.replace(r"\s+", " ", regex=True))

    # ── 4. Attendance → numérico ──────────────────────────────────────────────
    df["Attendance"] = (
        df["Attendance"]
        .astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )
    # Usamos mediana porque la asistencia suele tener valores extremos; la media
    # se desplaza demasiado con estadios muy llenos o muy vacíos y distorsiona el historial.
    median_att = df["Attendance"].median()
    df["Attendance"] = df["Attendance"].fillna(median_att)

    # ── 5. Year → int ─────────────────────────────────────────────────────────
    df["Year"] = df["Year"].astype(int)

    # ── 6. Variable objetivo ──────────────────────────────────────────────────
    df["Home Team Goals"] = pd.to_numeric(df["Home Team Goals"], errors="coerce").fillna(0)
    df["Away Team Goals"] = pd.to_numeric(df["Away Team Goals"], errors="coerce").fillna(0)

    conditions = [
        df["Home Team Goals"] > df["Away Team Goals"],
        df["Home Team Goals"] == df["Away Team Goals"],
        df["Home Team Goals"] < df["Away Team Goals"],
    ]
    df[TARGET_COL] = np.select(conditions, ["win", "draw", "loss"], default="draw")

    # ── 7. Features agregadas históricas por equipo (neutras a localía) ─────
    df = _add_team_aggregates(df)

    # ── 8. Features agregadas por estadio (se usan en otros componentes) ────
    df = _add_stadium_aggregates(df)

    return df


def _add_team_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula estadísticas históricas por equipo y features neutrales.

    Crea columnas por partido:
      - `team_a` / `team_b` ordenadas alfabéticamente
      - stats históricas asignadas a `team_a_*` / `team_b_*`
      - `head_to_head_a_wins`: victorias PREVIAS del team_a (sin data leakage)
      - `head_to_head_b_wins`: victorias PREVIAS del team_b (sin data leakage)

    FIX: el H2H se calcula con expanding().shift(1) ordenado por Year para
    excluir el partido actual y eliminar el data leakage que inflaba la
    importancia de esta feature (era 34.5%) y generaba sesgo hacia team_a.
    """
    # Winner por nombre
    df["winner_name"] = np.where(
        df["Home Team Goals"] > df["Away Team Goals"],
        df["Home Team Name"],
        np.where(df["Home Team Goals"] < df["Away Team Goals"], df["Away Team Name"], "Draw")
    )

    # Construir historial completo por equipo (independiente de localía)
    home = df[["Home Team Name", "Home Team Goals", "Away Team Goals", "winner_name"]].copy()
    home.columns = ["team", "goals_scored", "goals_conceded", "winner_name"]
    home["win"] = (home["winner_name"] == home["team"]).astype(int)

    away = df[["Away Team Name", "Away Team Goals", "Home Team Goals", "winner_name"]].copy()
    away.columns = ["team", "goals_scored", "goals_conceded", "winner_name"]
    away["win"] = (away["winner_name"] == away["team"]).astype(int)

    all_matches = pd.concat([home, away], ignore_index=True)

    team_stats = all_matches.groupby("team").agg(
        win_rate=("win", "mean"),
        avg_goals_scored=("goals_scored", "mean"),
        avg_goals_conceded=("goals_conceded", "mean"),
    ).reset_index()

    stats_map = team_stats.set_index("team").to_dict(orient="index")

    # Team A / Team B neutros (orden alfabético)
    df["team_a"] = df.apply(
        lambda r: sorted([r["Home Team Name"], r["Away Team Name"]])[0], axis=1
    )
    df["team_b"] = df.apply(
        lambda r: sorted([r["Home Team Name"], r["Away Team Name"]])[1], axis=1
    )

    # Mapear stats a team_a / team_b
    def _map_stats(team, key, default=0.0):
        entry = stats_map.get(team)
        if entry is None:
            return default
        return entry.get(key, default)

    df["team_a_win_rate"] = df["team_a"].apply(lambda t: _map_stats(t, "win_rate", 0.5))
    df["team_b_win_rate"] = df["team_b"].apply(lambda t: _map_stats(t, "win_rate", 0.5))
    df["team_a_avg_goals_scored"] = df["team_a"].apply(lambda t: _map_stats(t, "avg_goals_scored", 1.4))
    df["team_b_avg_goals_scored"] = df["team_b"].apply(lambda t: _map_stats(t, "avg_goals_scored", 1.4))
    df["team_a_avg_goals_conceded"] = df["team_a"].apply(lambda t: _map_stats(t, "avg_goals_conceded", 1.4))
    df["team_b_avg_goals_conceded"] = df["team_b"].apply(lambda t: _map_stats(t, "avg_goals_conceded", 1.4))

    # ── FIX: Head-to-head SIN data leakage ───────────────────────────────────
    # Ordenamos por Year y aplicamos shift(1).expanding() para contar solo
    # victorias previas; así evitamos leakage y la feature no usa el partido actual.
    df["pair_key"] = df.apply(
        lambda r: " | ".join(sorted([r["Home Team Name"], r["Away Team Name"]])), axis=1
    )
    df["winner_is_team_a"] = (df["winner_name"] == df["team_a"]).astype(int)

    df = df.sort_values("Year").reset_index(drop=True)

    df["head_to_head_a_wins"] = (
        df.groupby("pair_key")["winner_is_team_a"]
        .transform(lambda x: x.shift(1).expanding().sum().fillna(0))
        .astype(int)
    )
    df["head_to_head_b_wins"] = (
        df.groupby("pair_key")["winner_is_team_a"]
        .transform(lambda x: (1 - x).shift(1).expanding().sum().fillna(0))
        .astype(int)
    )

    # Limpiar columnas temporales
    df = df.drop(columns=["winner_name", "pair_key", "winner_is_team_a"], errors="ignore")

    return df


def _mirror_matches(df: pd.DataFrame) -> pd.DataFrame:
    """
    Por cada partido original crea una copia espejada (Home ↔ Away).
    Esto elimina el sesgo de registro del dataset donde el equipo
    ganador casi siempre aparece en la columna Home.
    """
    mirror = df.copy()
    mirror["Home Team Name"] = df["Away Team Name"]
    mirror["Away Team Name"] = df["Home Team Name"]
    mirror["Home Team Goals"] = df["Away Team Goals"]
    mirror["Away Team Goals"] = df["Home Team Goals"]

    # Invertir resultado respecto al equipo local
    result_map = {"win": "loss", "loss": "win", "draw": "draw"}
    mirror[TARGET_COL] = mirror[TARGET_COL].map(result_map)

    return pd.concat([df, mirror], ignore_index=True)


def _add_stadium_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula estadísticas históricas por estadio y las une al DataFrame."""
    agg = df.groupby("Stadium").agg(
        stadium_home_win_rate=("result", lambda x: (x == "win").mean()),
        stadium_avg_goals=("Home Team Goals",
                           lambda x: x.mean() + df.loc[x.index, "Away Team Goals"].mean()),
        stadium_avg_attendance=("Attendance", "mean"),
        stadium_avg_home_goals=("Home Team Goals", "mean"),
        stadium_avg_away_goals=("Away Team Goals", "mean"),
        stadium_avg_goal_diff=(
            "Home Team Goals",
            lambda x: (x - df.loc[x.index, "Away Team Goals"]).mean()
        ),
    ).reset_index()

    df = df.merge(agg, on="Stadium", how="left")

    # Versión normalizada de attendance para clustering
    att_max = df["stadium_avg_attendance"].max()
    att_min = df["stadium_avg_attendance"].min()
    df["stadium_avg_attendance_norm"] = (
        (df["stadium_avg_attendance"] - att_min) / (att_max - att_min + 1e-8)
    )
    return df