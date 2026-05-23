"""
Pipeline de Entrenamiento — Modelo No Supervisado
K-Means Clustering para agrupación de partidos/estadios por comportamiento.

Uso:
    python train_clustering.py --data data/WorldCupMatches.csv
    python train_clustering.py --data data/WorldCupMatches.csv --k 4  # k fijo

Salida serializada:
    models/clustering_pipeline.pkl   → Pipeline completo (scaler + KMeans)
    models/clustering_meta.json      → Métricas (silhouette, inercia), centroides y perfiles
"""

import argparse
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import (
    CLUSTERING_ALGORITHM,
    CLUSTERING_BASE_N_INIT,
    CLUSTERING_FINAL_N_INIT,
    CLUSTERING_MAX_ITER,
    CLUSTERING_META_PATH,
    CLUSTERING_PIPELINE_PATH,
    DEFAULT_RANDOM_STATE,
    K_RANGE_MAX,
    K_RANGE_MIN,
)

from utils.data_utils import (
    FEATURE_COLS_CLUSTERING,
    TARGET_COL,
    load_and_clean,
)

warnings.filterwarnings("ignore")
K_RANGE = range(K_RANGE_MIN, K_RANGE_MAX + 1)
RANDOM_STATE = DEFAULT_RANDOM_STATE


# ─── Selección automática de k ────────────────────────────────────────────────
def find_optimal_k(X_scaled: np.ndarray, k_range=K_RANGE) -> dict:
    """
    Determina el k óptimo usando:
      1. Método del codo (segunda diferencia de la inercia)
      2. Índice de silueta (máximo)
    Devuelve métricas completas para todos los k evaluados.
    """
    inertias = []
    silhouettes = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=CLUSTERING_BASE_N_INIT)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_scaled, labels) if k > 1 else 0.0
        silhouettes.append(float(sil))

    k_list = list(k_range)

    # Método del codo: k con mayor segunda diferencia (curvatura máxima)
    if len(inertias) >= 3:
        diffs = np.diff(inertias)
        second_diffs = np.diff(diffs)
        elbow_idx = int(np.argmax(second_diffs)) + 2   # +2 por doble diff
        k_elbow = k_list[elbow_idx] if elbow_idx < len(k_list) else k_list[0]
    else:
        k_elbow = k_list[0]

    # Silueta: k con mayor valor
    k_silhouette = k_list[int(np.argmax(silhouettes))]

    # Consenso: si ambos coinciden → usar ese; si no → preferir silueta
    k_optimal = k_silhouette if k_silhouette == k_elbow else k_silhouette

    return {
        "k_values": k_list,
        "inertias": [float(i) for i in inertias],
        "silhouettes": silhouettes,
        "k_elbow": int(k_elbow),
        "k_silhouette": int(k_silhouette),
        "k_optimal": int(k_optimal),
    }


# ─── Construcción del pipeline ────────────────────────────────────────────────
def build_clustering_pipeline(k: int) -> Pipeline:
    """
    Pipeline de clustering:
      StandardScaler → KMeans(n_clusters=k)
    """
    pipeline = Pipeline(
        steps=[
            # KMeans trabaja sobre distancias euclidianas; mantenemos una escala
            # estándar consistente con el pipeline ya entrenado para no alterar su comportamiento.
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(
                n_clusters=k,
                random_state=RANDOM_STATE,
                n_init=CLUSTERING_FINAL_N_INIT,
                max_iter=CLUSTERING_MAX_ITER,
                algorithm=CLUSTERING_ALGORITHM,
            )),
        ]
    )
    return pipeline


# ─── Caracterización de clústeres ─────────────────────────────────────────────
def characterize_clusters(df: pd.DataFrame, labels: np.ndarray,
                           features: list) -> list:
    """
    Genera un perfil interpretable para cada clúster.
    Incluye estadísticas de features originales (sin escalar) y
    la distribución de resultados dentro de cada grupo.
    """
    df_cluster = df.copy()
    df_cluster["cluster"] = labels

    profiles = []
    for k in sorted(df_cluster["cluster"].unique()):
        subset = df_cluster[df_cluster["cluster"] == k]

        # Estadísticas de features numéricas originales
        stats = {}
        for feat in features:
            if feat in subset.columns:
                stats[feat] = {
                    "mean": round(float(subset[feat].mean()), 4),
                    "std":  round(float(subset[feat].std()), 4),
                    "min":  round(float(subset[feat].min()), 4),
                    "max":  round(float(subset[feat].max()), 4),
                }

        # Distribución de resultados (win/draw/loss)
        if TARGET_COL in subset.columns:
            result_dist = subset[TARGET_COL].value_counts(normalize=True).round(4)
            result_dict = result_dist.to_dict()
        else:
            result_dict = {}

        # Estadios más representativos del clúster
        if "Stadium" in subset.columns:
            top_stadiums = subset["Stadium"].value_counts().head(5).index.tolist()
        else:
            top_stadiums = []

        # Etiqueta descriptiva automática basada en comportamiento
        label = _auto_label(stats)

        profiles.append({
            "cluster_id": int(k),
            "n_matches": int(len(subset)),
            "label": label,
            "feature_stats": stats,
            "result_distribution": result_dict,
            "top_stadiums": top_stadiums,
        })

    return profiles


def _auto_label(stats: dict) -> str:
    """Genera una etiqueta descriptiva automática para el clúster."""
    win_rate = stats.get("stadium_home_win_rate", {}).get("mean", 0.5)
    avg_goals = stats.get("stadium_avg_goals", {}).get("mean", 2.5)
    avg_att = stats.get("stadium_avg_attendance_norm", {}).get("mean", 0.5)

    parts = []
    if win_rate > 0.55:
        parts.append("Alta tasa victoria local")
    elif win_rate < 0.35:
        parts.append("Baja tasa victoria local")
    else:
        parts.append("Resultado equilibrado")

    if avg_goals > 3.5:
        parts.append("ofensivo")
    elif avg_goals < 2.0:
        parts.append("defensivo")

    if avg_att > 0.7:
        parts.append("alta asistencia")
    elif avg_att < 0.3:
        parts.append("baja asistencia")

    return " | ".join(parts) if parts else "Perfil mixto"


# ─── Entrenamiento ────────────────────────────────────────────────────────────
def train(csv_path: str, k_fixed: int = None) -> None:
    """
    Entrena el pipeline de clustering.

    Args:
        csv_path: Ruta al WorldCupMatches.csv
        k_fixed:  Si se especifica, usa ese k en lugar de la selección automática
    """
    print("=" * 60)
    print("  PIPELINE NO SUPERVISADO — K-Means Clustering")
    print("=" * 60)

    # ── 1. Carga ──────────────────────────────────────────────────────────────
    print("\n[1/5] Cargando y limpiando dataset...")
    df = load_and_clean(csv_path)
    print(f"      Registros: {len(df)}")

    # ── 2. Selección de features ──────────────────────────────────────────────
    # Agregar por estadio para clustering a nivel de estadio
    stadium_df = df.groupby("Stadium").agg(
        stadium_avg_home_goals=("Home Team Goals", "mean"),
        stadium_avg_away_goals=("Away Team Goals", "mean"),
        stadium_avg_attendance_norm=("stadium_avg_attendance_norm", "mean"),
        stadium_home_win_rate=("stadium_home_win_rate", "mean"),
        stadium_avg_goal_diff=("stadium_avg_goal_diff", "mean"),
    ).reset_index()

    available_features = [c for c in FEATURE_COLS_CLUSTERING if c in stadium_df.columns]
    X_stadium = stadium_df[available_features].copy()

    print(f"\n[2/5] Features para clustering a nivel de estadio ({len(available_features)}):")
    for f in available_features:
        print(f"      • {f}")
    print(f"      Estadios únicos: {len(X_stadium)}")

    X_np = X_stadium.values
    n_samples = len(X_np)

    # ── 3. Selección de k ─────────────────────────────────────────────────────
    print("\n[3/5] Determinando k óptimo...")
    # k máximo: min(8, n_samples - 1) para cumplir restricción de silhouette
    k_max = min(8, n_samples - 1)
    dynamic_range = range(2, k_max + 1)
    k_analysis = find_optimal_k(
        StandardScaler().fit_transform(X_np),
        k_range=dynamic_range
    )

    if k_fixed:
        k_optimal = k_fixed
        print(f"      k fijo especificado: {k_optimal}")
    else:
        k_optimal = k_analysis["k_optimal"]
        print(f"      k por silueta: {k_analysis['k_silhouette']}")
        print(f"      k por codo:    {k_analysis['k_elbow']}")
        print(f"      k seleccionado: {k_optimal}")

    for k, sil in zip(k_analysis["k_values"], k_analysis["silhouettes"]):
        marker = " ◄" if k == k_optimal else ""
        print(f"        k={k}: silhouette={sil:.4f}{marker}")

    # ── 4. Entrenamiento final ────────────────────────────────────────────────
    print(f"\n[4/5] Entrenando pipeline con k={k_optimal}...")
    pipeline = build_clustering_pipeline(k_optimal)
    pipeline.fit(X_np)

    labels = pipeline.named_steps["kmeans"].labels_
    X_scaled = pipeline.named_steps["scaler"].transform(X_np)

    final_silhouette = float(silhouette_score(X_scaled, labels))
    final_inertia = float(pipeline.named_steps["kmeans"].inertia_)
    sil_samples = silhouette_samples(X_scaled, labels)

    print(f"      Índice de silueta final: {final_silhouette:.4f}")
    print(f"      Inercia final:           {final_inertia:.2f}")

    # ── 5. Caracterización de clústeres ──────────────────────────────────────
    print("\n[5/5] Caracterizando clústeres...")

    # Unir labels al df de estadios para caracterizar
    stadium_df["cluster"] = labels
    # Hacer join al df original para distribución de resultados
    df_with_clusters = df.merge(
        stadium_df[["Stadium", "cluster"]], on="Stadium", how="left"
    )

    profiles = characterize_clusters(df_with_clusters, df_with_clusters["cluster"].values,
                                     available_features)

    for p in profiles:
        print(f"\n  Clúster {p['cluster_id']}: {p['label']}")
        print(f"    Estadios: {p['n_matches']} partidos")
        if p["result_distribution"]:
            for res, pct in p["result_distribution"].items():
                print(f"    {res}: {pct:.1%}")
        print(f"    Top estadios: {', '.join(p['top_stadiums'][:3])}")

    # ── 6. Serialización ──────────────────────────────────────────────────────
    # Adjuntar metadata al pipeline para uso en predicción
    pipeline.input_features_ = available_features
    pipeline.k_optimal_ = k_optimal
    pipeline.stadium_profiles_ = stadium_df[["Stadium", "cluster"]].set_index("Stadium")["cluster"].to_dict()

    joblib.dump(pipeline, CLUSTERING_PIPELINE_PATH, compress=3)
    print(f"\n  Pipeline serializado → {CLUSTERING_PIPELINE_PATH}")

    # Centroides en espacio original (inverso del scaler)
    scaler = pipeline.named_steps["scaler"]
    centroids_scaled = pipeline.named_steps["kmeans"].cluster_centers_
    centroids_original = scaler.inverse_transform(centroids_scaled)
    centroids_dict = {}
    for i, centroid in enumerate(centroids_original):
        centroids_dict[str(i)] = dict(zip(available_features, centroid.tolist()))

    meta = {
        "model": "KMeans",
        "features": available_features,
        "k_optimal": int(k_optimal),
        "silhouette_score": round(final_silhouette, 4),
        "inertia": round(final_inertia, 2),
        "k_analysis": k_analysis,
        "cluster_profiles": profiles,
        "centroids": centroids_dict,
        "n_samples": int(len(stadium_df)),
    }

    with open(CLUSTERING_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  Métricas guardadas  → {CLUSTERING_META_PATH}")
    print("\n" + "=" * 60)
    print("  Entrenamiento de clustering completado exitosamente.")
    print("=" * 60)


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrena el pipeline K-Means para Copa Mundial."
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Ruta al archivo WorldCupMatches.csv",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Número fijo de clústeres (opcional; si no se especifica, se selecciona automáticamente)",
    )
    args = parser.parse_args()
    train(csv_path=args.data, k_fixed=args.k)
