"""
Flask Application Factory
WorldCup ML · UPTC
"""

import logging
import os
import sys

from config import AUGMENTED_DATASET_PATH, DEFAULT_DATASET_PATH, ROOT, STATIC_DIR, TEMPLATES_DIR

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def create_app(dataset_path: str = None):
    """Crea y configura la aplicación Flask.

    Args:
        dataset_path (str, optional): Ruta explícita al CSV histórico.

    Returns:
        Flask: Aplicación Flask configurada con blueprints, errores y servicios.
    """
    from flask import Flask
    from app.controllers.routes import (
        main_bp, prediccion_bp, eda_bp,
        cluster_bp, metricas_bp, historial_bp, api_bp,
    )
    from app.persistence.repositories import DatasetRepository
    from app.services.app_services import ServiceContainer

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    app = Flask(
        __name__,
        template_folder=TEMPLATES_DIR,
        static_folder=STATIC_DIR,
    )
    app.secret_key = os.environ.get("SECRET_KEY", "worldcup-ml-uptc-2026")

    if dataset_path:
        DatasetRepository.configure(dataset_path)
    else:
        # Preferimos el CSV aumentado si existe porque conserva el comportamiento original
        # y agrega datos espejados para mitigar sesgos de localía.
        if os.path.exists(AUGMENTED_DATASET_PATH):
            DatasetRepository.configure(AUGMENTED_DATASET_PATH)
        else:
            DatasetRepository.configure(DEFAULT_DATASET_PATH)

    app.jinja_env.globals["enumerate"] = enumerate

    with app.app_context():
        ServiceContainer.initialize()

    app.register_blueprint(main_bp)
    app.register_blueprint(prediccion_bp)
    app.register_blueprint(eda_bp)
    app.register_blueprint(cluster_bp)
    app.register_blueprint(metricas_bp)
    app.register_blueprint(historial_bp)
    app.register_blueprint(api_bp)

    @app.errorhandler(404)
    def not_found(e):
        from flask import render_template
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def server_error(e):
        from flask import render_template
        return render_template("500.html"), 500

    return app
