"""
Punto de entrada de la aplicación Flask
WorldCup ML · UPTC

Uso:
    python run.py
    python run.py --data ruta/al/WorldCupMatches.csv
    python run.py --port 8080 --debug
"""

import argparse
import os
import sys

from config import DEFAULT_DATASET_PATH, DEFAULT_HOST, DEFAULT_PORT

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    """Arranca la aplicación Flask desde la línea de comandos.

    Returns:
        None: Levanta el servidor Flask o informa el error en consola.
    """
    parser = argparse.ArgumentParser(
        description="Servidor Flask — WorldCup ML · UPTC"
    )
    parser.add_argument(
        "--data",
        default=DEFAULT_DATASET_PATH,
        help="Ruta al dataset WorldCupMatches.csv (default: data/WorldCupMatches.csv)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Host del servidor (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Puerto del servidor (default: 5000)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Activar modo debug de Flask",
    )
    args = parser.parse_args()

    try:
        from app import create_app
        flask_app = create_app(dataset_path=args.data)
    except FileNotFoundError as exc:
        print(f"ERROR: No se pudo iniciar la aplicación porque falta un archivo requerido.\n{exc}")
        sys.exit(1)
    except Exception as exc:
        print(
            "ERROR: No se pudo inicializar la aplicación Flask. "
            "Revisa que el dataset y los modelos existan en data/ y models/."
        )
        print(f"Detalle técnico: {exc}")
        sys.exit(1)

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║   WORLDCUP ML — Servidor Flask                          ║")
    print("║   UPTC · Electiva II: Machine Learning Aplicado         ║")
    print("╠" + "═" * 58 + "╣")
    print(f"║   URL:     http://{args.host}:{args.port:<38}║")
    print(f"║   Dataset: {args.data[-47:] if len(args.data) > 47 else args.data:<47}║")
    print(f"║   Debug:   {'Activado' if args.debug else 'Desactivado':<49}║")
    print("╚" + "═" * 58 + "╝\n")

    try:
        flask_app.run(host=args.host, port=args.port, debug=args.debug)
    except Exception as exc:
        print(
            "ERROR: El servidor Flask no pudo arrancar. "
            "Revisa si el puerto está ocupado o si faltan dependencias."
        )
        print(f"Detalle técnico: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
