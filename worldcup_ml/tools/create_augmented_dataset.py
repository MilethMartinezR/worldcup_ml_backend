"""Genera un CSV aumentado con partidos originales y espejados.

Uso:
    python tools/create_augmented_dataset.py
"""

import os

import numpy as np
import pandas as pd

from config import AUGMENTED_DATASET_PATH, DEFAULT_DATASET_PATH


def main() -> None:
    """Genera `WorldCupMatches_augmented.csv` a partir del dataset original.

    Returns:
        None: Escribe el CSV aumentado en disco.

    Raises:
        FileNotFoundError: Si el CSV original no existe.
    """
    if not os.path.exists(DEFAULT_DATASET_PATH):
        raise FileNotFoundError(f"Dataset original no encontrado: {DEFAULT_DATASET_PATH}")

    print("Cargando dataset original:", DEFAULT_DATASET_PATH)
    df = pd.read_csv(DEFAULT_DATASET_PATH)
    df.columns = df.columns.str.strip()

    # Limpiamos textos para que el espejo preserve la misma cardinalidad de categorías.
    str_cols = [c for c in ["Stadium", "City", "Home Team Name", "Away Team Name"] if c in df.columns]
    for col in str_cols:
        df[col] = (
            df[col].astype(str)
            .str.strip()
            .str.title()
            .str.replace(r"\s+", " ", regex=True)
        )

    if "Home Team Goals" in df.columns and "Away Team Goals" in df.columns:
        df["Home Team Goals"] = pd.to_numeric(df["Home Team Goals"], errors="coerce").fillna(0).astype(int)
        df["Away Team Goals"] = pd.to_numeric(df["Away Team Goals"], errors="coerce").fillna(0).astype(int)

    mirror = df.copy()
    if "Home Team Name" in df.columns:
        mirror["Home Team Name"] = df["Away Team Name"]
    if "Away Team Name" in df.columns:
        mirror["Away Team Name"] = df["Home Team Name"]
    if "Home Team Goals" in df.columns:
        mirror["Home Team Goals"] = df["Away Team Goals"]
    if "Away Team Goals" in df.columns:
        mirror["Away Team Goals"] = df["Home Team Goals"]

    if "result" in df.columns:
        result_map = {"win": "loss", "loss": "win", "draw": "draw"}
        mirror["result"] = mirror["result"].map(result_map)

    aug = pd.concat([df, mirror], ignore_index=True)
    aug.to_csv(AUGMENTED_DATASET_PATH, index=False)
    print("CSV aumentado creado en:", AUGMENTED_DATASET_PATH)


if __name__ == "__main__":
    main()