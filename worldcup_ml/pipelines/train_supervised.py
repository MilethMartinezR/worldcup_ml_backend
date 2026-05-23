"""
Pipeline de Entrenamiento — Modelo Supervisado
Random Forest Classifier para predicción de resultado de partido.

Uso:
    python train_supervised.py --data data/WorldCupMatches.csv
    python train_supervised.py --data data/WorldCupMatches.csv --tune  # con GridSearchCV

Salida serializada:
    models/supervised_pipeline.pkl   → Pipeline completo (preprocesador + modelo)
    models/supervised_meta.json      → Métricas, parámetros y feature importances
"""

import argparse
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

# Ruta raíz del proyecto
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import (
    DEFAULT_RANDOM_STATE,
    SUPERVISED_DEFAULT_PARAMS,
    SUPERVISED_META_PATH,
    SUPERVISED_PARAM_GRID,
    SUPERVISED_PIPELINE_PATH,
)

from utils.data_utils import (
    CATEGORICAL_COLS,
    FEATURE_COLS_SUPERVISED,
    NUMERIC_COLS,
    TARGET_COL,
    load_and_clean,
)

warnings.filterwarnings("ignore")


# ─── Construcción del pipeline ────────────────────────────────────────────────
def build_preprocessor() -> ColumnTransformer:
    """
    Preprocesador con dos ramas:
      - Categóricas: OrdinalEncoder (handle_unknown='use_encoded_value')
      - Numéricas: StandardScaler
    """
    categorical_features = CATEGORICAL_COLS
    numeric_features = NUMERIC_COLS

    # Estandarizamos las variables numéricas para que mantengan magnitudes
    # comparables durante el entrenamiento y la validación cruzada.
    numeric_transformer = StandardScaler()

    transformers = []
    if categorical_features:
        categorical_transformer = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        )
        transformers.append(("cat", categorical_transformer, categorical_features))
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_pipeline(params: dict = None) -> Pipeline:
    """Construye el Pipeline completo: preprocesador + RandomForestClassifier."""
    if params is None:
        params = SUPERVISED_DEFAULT_PARAMS

    preprocessor = build_preprocessor()
    classifier = RandomForestClassifier(**params)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


# ─── Entrenamiento ────────────────────────────────────────────────────────────
def train(csv_path: str, tune: bool = False) -> None:
    """
    Entrena el modelo supervisado completo.

    Args:
        csv_path: Ruta al WorldCupMatches.csv
        tune:     Si True, ejecuta GridSearchCV para optimizar hiperparámetros
    """
    print("=" * 60)
    print("  PIPELINE SUPERVISADO — Random Forest Classifier")
    print("=" * 60)

    # ── 1. Carga y limpieza ───────────────────────────────────────────────────
    print("\n[1/5] Cargando y limpiando dataset...")
    # Si existe versión aumentada, preferirla
    augmented = None
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidate = os.path.join(root, "data", "WorldCupMatches_augmented.csv")
        if os.path.exists(candidate):
            augmented = candidate
    except Exception:
        augmented = None

    use_path = augmented or csv_path
    print(f"    Usando dataset: {use_path}")
    df = load_and_clean(use_path)
    print(f"      Registros cargados: {len(df)}")
    print(f"      Distribución de clases:\n{df[TARGET_COL].value_counts().to_string()}")

    # ── 2. Construir target neutral y selección de features ────────────────
    # Crear team_a/team_b por orden alfabético para neutralidad
    df["team_a"] = df.apply(lambda r: sorted([r["Home Team Name"], r["Away Team Name"]])[0], axis=1)
    df["team_b"] = df.apply(lambda r: sorted([r["Home Team Name"], r["Away Team Name"]])[1], axis=1)
    # Winner absoluto por nombre
    df["winner_name"] = np.where(
        df["Home Team Goals"] > df["Away Team Goals"],
        df["Home Team Name"],
        np.where(df["Home Team Goals"] < df["Away Team Goals"], df["Away Team Name"], "draw")
    )
    # Mapear a 'team_a' / 'team_b' / 'draw'
    def _map_winner(row):
        if row["winner_name"] == "draw":
            return "draw"
        if row["winner_name"] == row["team_a"]:
            return "team_a"
        return "team_b"

    df["winner_label"] = df.apply(_map_winner, axis=1)

    # Usar solo columnas que existen en el df
    available_features = [c for c in FEATURE_COLS_SUPERVISED if c in df.columns]
    X = df[available_features].copy()
    y = df["winner_label"].copy()

    print(f"\n[2/5] Features seleccionadas ({len(available_features)}):")
    for f in available_features:
        print(f"      • {f}")

    # ── 3. Encodear target ───────────────────────────────────────────────────
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    classes = list(label_encoder.classes_)
    print(f"\n      Clases del target: {classes}")

    # ── 4. Cross-validation base ─────────────────────────────────────────────
    print("\n[3/5] Evaluando con validación cruzada estratificada (5-fold)...")
    pipeline_base = build_pipeline()
    # StratifiedKFold conserva la proporción de clases en cada fold, evitando
    # evaluaciones optimistas o inestables cuando win/draw/loss están desbalanceadas.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    cv_scores = cross_val_score(
        pipeline_base, X, y_encoded, cv=cv, scoring="f1_macro", n_jobs=-1
    )
    print(f"      F1-macro CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── 5. Optimización de hiperparámetros (opcional) ────────────────────────
    best_params = SUPERVISED_DEFAULT_PARAMS.copy()

    if tune:
        print("\n[4/5] GridSearchCV para optimización de hiperparámetros...")
        pipeline_for_grid = build_pipeline()
        grid_search = GridSearchCV(
            pipeline_for_grid,
            SUPERVISED_PARAM_GRID,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=1,
            refit=True,
        )
        grid_search.fit(X, y_encoded)
        print(f"      Mejor F1-macro: {grid_search.best_score_:.4f}")
        print(f"      Mejores params: {grid_search.best_params_}")

        # Extraer sólo los params del clasificador
        best_params.update({
            k.replace("classifier__", ""): v
            for k, v in grid_search.best_params_.items()
        })
    else:
        print("\n[4/5] Usando hiperparámetros predefinidos (usa --tune para GridSearch).")

    # ── 6. Entrenamiento final con todos los datos ────────────────────────────
    print("\n[5/5] Entrenando pipeline final con todos los datos...")
    final_pipeline = build_pipeline(best_params)
    final_pipeline.fit(X, y_encoded)

    # Métricas en training (referencia)
    y_pred_train = final_pipeline.predict(X)
    train_acc = accuracy_score(y_encoded, y_pred_train)
    train_f1 = f1_score(y_encoded, y_pred_train, average="macro")
    cm = confusion_matrix(y_encoded, y_pred_train)
    report = classification_report(
        y_encoded, y_pred_train, target_names=classes, output_dict=True
    )

    # Feature importances
    rf_model = final_pipeline.named_steps["classifier"]
    feature_names_out = list(available_features)

    importances = dict(zip(
        feature_names_out,
        rf_model.feature_importances_.tolist()
    ))
    importances_sorted = dict(
        sorted(importances.items(), key=lambda x: x[1], reverse=True)
    )

    print(f"\n  Accuracy (train): {train_acc:.4f}")
    print(f"  F1-macro  (train): {train_f1:.4f}")
    print(f"  F1-macro  (CV):    {cv_scores.mean():.4f}")
    print(f"\n  Top-5 features más importantes:")
    for feat, imp in list(importances_sorted.items())[:5]:
        print(f"    {feat}: {imp:.4f}")

    # ── 7. Serialización ──────────────────────────────────────────────────────
    # Adjuntar el LabelEncoder al pipeline para que el pipeline de predicción
    # pueda decodificar la salida numérica a 'win'/'draw'/'loss'
    final_pipeline.label_encoder_ = label_encoder
    final_pipeline.input_features_ = available_features

    joblib.dump(final_pipeline, SUPERVISED_PIPELINE_PATH, compress=3)
    print(f"\n  Pipeline serializado -> {SUPERVISED_PIPELINE_PATH}")

    # Meta JSON con métricas y parámetros
    meta = {
        "model": "RandomForestClassifier",
        "features": available_features,
        "target": TARGET_COL,
        "classes": classes,
        "train_accuracy": round(train_acc, 4),
        "train_f1_macro": round(train_f1, 4),
        "cv_f1_macro_mean": round(float(cv_scores.mean()), 4),
        "cv_f1_macro_std": round(float(cv_scores.std()), 4),
        "best_params": best_params,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "feature_importances": importances_sorted,
        "n_samples": int(len(df)),
        "class_distribution": df[TARGET_COL].value_counts().to_dict(),
    }

    with open(SUPERVISED_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  Métricas guardadas  -> {SUPERVISED_META_PATH}")
    print("\n" + "=" * 60)
    print("  Entrenamiento supervisado completado exitosamente.")
    print("=" * 60)


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrena el pipeline supervisado (Random Forest) para Copa Mundial."
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Ruta al archivo WorldCupMatches.csv",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        default=False,
        help="Activar GridSearchCV para optimización de hiperparámetros",
    )
    args = parser.parse_args()
    train(csv_path=args.data, tune=args.tune)
