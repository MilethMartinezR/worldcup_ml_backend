"""
Script maestro — Entrena ambos pipelines en secuencia.

Uso:
    python train_all.py --data data/WorldCupMatches.csv
    python train_all.py --data data/WorldCupMatches.csv --tune  # con GridSearch
    python train_all.py --data data/WorldCupMatches.csv --k 4   # k fijo para clustering
"""

import argparse
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pipelines.train_supervised import train as train_supervised
from pipelines.train_clustering import train as train_clustering


def main():
    """Entrena el modelo supervisado y el de clustering en secuencia.

    Returns:
        None: Serializa ambos pipelines o informa el error en consola.
    """
    parser = argparse.ArgumentParser(
        description="Entrena ambos pipelines (supervisado + clustering) para Copa Mundial ML."
    )
    parser.add_argument("--data", required=True,
                        help="Ruta al archivo WorldCupMatches.csv")
    parser.add_argument("--tune", action="store_true", default=False,
                        help="Activar GridSearchCV para el modelo supervisado")
    parser.add_argument("--k", type=int, default=None,
                        help="K fijo para K-Means (opcional)")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(
            f"ERROR: No se encontró el dataset en: {args.data}. "
            "Revisa la ruta o copia WorldCupMatches.csv dentro de data/."
        )
        sys.exit(1)

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║   WORLDCUP ML — ENTRENAMIENTO DE PIPELINES              ║")
    print("║   UPTC · Electiva II: Machine Learning Aplicado         ║")
    print("╚" + "═" * 58 + "╝\n")

    try:
        # ── 1. Modelo Supervisado ─────────────────────────────────────────────
        train_supervised(csv_path=args.data, tune=args.tune)

        print()

        # ── 2. Modelo No Supervisado ──────────────────────────────────────────
        train_clustering(csv_path=args.data, k_fixed=args.k)

        print()
        print("╔" + "═" * 58 + "╗")
        print("║   AMBOS PIPELINES ENTRENADOS Y SERIALIZADOS             ║")
        print("║                                                          ║")
        print("║   models/supervised_pipeline.pkl                        ║")
        print("║   models/supervised_meta.json                           ║")
        print("║   models/clustering_pipeline.pkl                        ║")
        print("║   models/clustering_meta.json                           ║")
        print("╚" + "═" * 58 + "╝\n")
    except FileNotFoundError as exc:
        print(
            "ERROR: No se pudo completar el entrenamiento porque falta un archivo necesario. "
            "Verifica el CSV o que existan las carpetas models/ y data/."
        )
        print(f"Detalle técnico: {exc}")
        sys.exit(1)
    except Exception as exc:
        print(
            "ERROR: Falló el entrenamiento de uno de los pipelines. "
            "Revisa los mensajes anteriores y confirma que el dataset esté limpio y completo."
        )
        print(f"Detalle técnico: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
