"""
Capa de Presentación / Controladores — Blueprints Flask
Expone los endpoints HTTP y delega la lógica a los servicios de aplicación.
WorldCup ML · UPTC

Endpoints:
  GET  /                  → Página principal (dashboard)
  POST /predecir          → Predicción de un partido
  GET  /eda               → Datos del análisis exploratorio
  GET  /clusteres         → Visualización de clusters K-Means
  GET  /metricas          → Métricas de evaluación de modelos
  GET  /historial         → Historial de predicciones
  POST /historial/clear   → Borrar historial
  GET  /api/autocomplete  → Datos para autocompletado (JSON)
  GET  /api/status        → Estado del sistema (JSON)
"""

import logging
from flask import (
    Blueprint, jsonify, render_template, request, abort
)

from app.services.app_services import (
    PrediccionService,
    EDAAppService,
    ClusterAppService,
    MetricasAppService,
    HistorialService,
)

logger = logging.getLogger(__name__)

# ─── Blueprints ───────────────────────────────────────────────────────────────
main_bp     = Blueprint("main",     __name__)
prediccion_bp = Blueprint("prediccion", __name__, url_prefix="/predecir")
eda_bp      = Blueprint("eda",      __name__, url_prefix="/eda")
cluster_bp  = Blueprint("cluster",  __name__, url_prefix="/clusteres")
metricas_bp = Blueprint("metricas", __name__, url_prefix="/metricas")
historial_bp = Blueprint("historial", __name__, url_prefix="/historial")
api_bp      = Blueprint("api",      __name__, url_prefix="/api")

# ─── Instancias de servicios ──────────────────────────────────────────────────
_prediccion_svc = PrediccionService()
_eda_svc        = EDAAppService()
_cluster_svc    = ClusterAppService()
_metricas_svc   = MetricasAppService()
_historial_svc  = HistorialService()


# ════════════════════════════════════════════════════════════════════════════════
# MAIN — Dashboard
# ════════════════════════════════════════════════════════════════════════════════
@main_bp.route("/")
def index():
    """Página principal: dashboard con resumen del sistema."""
    status      = _metricas_svc.get_system_status()
    stats       = _eda_svc.get_general_stats()
    sup_meta    = _metricas_svc.get_supervised_metrics()
    clus_meta   = _metricas_svc.get_clustering_metrics()
    recent_preds = _historial_svc.get_recent(5)

    return render_template(
        "index.html",
        status=status,
        stats=stats,
        sup_meta=sup_meta,
        clus_meta=clus_meta,
        recent_preds=recent_preds,
    )


# ════════════════════════════════════════════════════════════════════════════════
# PREDICCIÓN
# ════════════════════════════════════════════════════════════════════════════════
@prediccion_bp.route("/", methods=["GET"])
def prediccion_form():
    """Muestra el formulario de predicción."""
    autocomplete = _eda_svc.get_autocomplete_data()
    return render_template("prediccion.html", autocomplete=autocomplete, result=None)


@prediccion_bp.route("/", methods=["POST"])
def prediccion_submit():
    """Procesa el formulario y retorna la predicción."""
    autocomplete = _eda_svc.get_autocomplete_data()

    # Leer datos del formulario
    stadium    = request.form.get("stadium", "").strip()
    city       = request.form.get("city", "").strip()
    home_team  = request.form.get("home_team", "").strip()
    away_team  = request.form.get("away_team", "").strip()
    year       = request.form.get("year", "2026").strip()

    attendance_raw = request.form.get("attendance", "50000").strip().replace(",", "")

    # Validación básica en controlador
    errors = []
    if not stadium:    errors.append("El estadio es requerido.")
    if not city:       errors.append("La ciudad es requerida.")
    if not home_team:  errors.append("El equipo local es requerido.")
    if not away_team:  errors.append("El equipo visitante es requerido.")

    try:
        attendance = float(attendance_raw)
        if attendance <= 0:
            errors.append("La asistencia debe ser mayor a 0.")
    except ValueError:
        errors.append("La asistencia debe ser un número válido.")
        attendance = 0.0

    try:
        year_int = int(year)
    except ValueError:
        errors.append("El año debe ser un número entero.")
        year_int = 2026

    if errors:
        return render_template(
            "prediccion.html",
            autocomplete=autocomplete,
            result=None,
            errors=errors,
            form_data=request.form,
        )

    # Ejecutar predicción
    try:
        result = _prediccion_svc.predict(
            stadium=stadium, city=city,
            home_team=home_team, away_team=away_team,
            attendance=attendance, year=year_int,
        )
        return render_template(
            "prediccion.html",
            autocomplete=autocomplete,
            result=result,
            errors=None,
            form_data=request.form,
        )
    except (ValueError, RuntimeError) as exc:
        logger.warning("Predicción fallida: %s", exc)
        return render_template(
            "prediccion.html",
            autocomplete=autocomplete,
            result=None,
            errors=[str(exc)],
            form_data=request.form,
        )
    except Exception as exc:
        logger.error("Error inesperado en predicción: %s", exc, exc_info=True)
        return render_template(
            "prediccion.html",
            autocomplete=autocomplete,
            result=None,
            errors=["Error interno del servidor. Revisa los logs para más detalles."],
            form_data=request.form,
        )


# Endpoint JSON para predicción (útil para AJAX)
@prediccion_bp.route("/json", methods=["POST"])
def prediccion_json():
    """Endpoint JSON para predicción desde JavaScript."""
    data = request.get_json(force=True, silent=True) or {}

    try:
        result = _prediccion_svc.predict(
            stadium=data.get("stadium", ""),
            city=data.get("city", ""),
            home_team=data.get("home_team", ""),
            away_team=data.get("away_team", ""),
            attendance=float(data.get("attendance", 50000)),
            year=int(data.get("year", 2026)),
        )
        return jsonify({"success": True, "data": result})
    except (ValueError, RuntimeError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.error("Error inesperado en /predecir/json: %s", exc, exc_info=True)
        return jsonify({"success": False, "error": "Error interno del servidor."}), 500


# ════════════════════════════════════════════════════════════════════════════════
# EDA
# ════════════════════════════════════════════════════════════════════════════════
@eda_bp.route("/")
def eda():
    """Vista principal del EDA."""
    general     = _eda_svc.get_general_stats()
    evolution   = _eda_svc.get_historical_evolution()
    return render_template("eda.html", general=general, evolution=evolution)


@eda_bp.route("/goals-by-stadium")
def goals_by_stadium():
    """Datos de goles por estadio (JSON para gráficos)."""
    top_n = request.args.get("top", 15, type=int)
    data  = _eda_svc.get_goals_by_stadium(top_n=top_n)
    return jsonify(data)


@eda_bp.route("/win-rate-by-city")
def win_rate_by_city():
    """Datos de tasa de victorias por ciudad (JSON)."""
    return jsonify(_eda_svc.get_win_rate_by_city())


@eda_bp.route("/attendance-vs-result")
def attendance_vs_result():
    """Asistencia vs resultado (JSON)."""
    return jsonify(_eda_svc.get_attendance_vs_result())


@eda_bp.route("/historical-evolution")
def historical_evolution():
    """Evolución histórica (JSON)."""
    return jsonify(_eda_svc.get_historical_evolution())


@eda_bp.route("/top-teams")
def top_teams():
    """Top equipos por victorias (JSON)."""
    top_n = request.args.get("top", 10, type=int)
    return jsonify(_eda_svc.get_top_teams(top_n=top_n))


@eda_bp.route("/correlation")
def correlation():
    """Correlación asistencia-goles (JSON)."""
    return jsonify(_eda_svc.get_correlation_attendance_goals())


# ════════════════════════════════════════════════════════════════════════════════
# CLÚSTERES
# ════════════════════════════════════════════════════════════════════════════════
@cluster_bp.route("/")
def clusteres():
    """Vista de clústeres K-Means."""
    profiles  = _cluster_svc.get_all_profiles()
    meta      = _cluster_svc.get_meta()
    k_analysis = _cluster_svc.get_k_analysis()
    return render_template(
        "clusteres.html",
        profiles=profiles,
        meta=meta,
        k_analysis=k_analysis,
    )


@cluster_bp.route("/data")
def clusteres_data():
    """Datos de clústeres en JSON."""
    return jsonify({
        "profiles":   _cluster_svc.get_all_profiles(),
        "meta":       _cluster_svc.get_meta(),
        "k_analysis": _cluster_svc.get_k_analysis(),
    })


# ════════════════════════════════════════════════════════════════════════════════
# MÉTRICAS
# ════════════════════════════════════════════════════════════════════════════════
@metricas_bp.route("/")
def metricas():
    """Vista de métricas de evaluación de ambos modelos."""
    sup  = _metricas_svc.get_supervised_metrics()
    clus = _metricas_svc.get_clustering_metrics()
    return render_template("metricas.html", supervised=sup, clustering=clus)


@metricas_bp.route("/supervisado")
def metricas_supervisado():
    """Métricas del modelo supervisado (JSON)."""
    return jsonify(_metricas_svc.get_supervised_metrics())


@metricas_bp.route("/clustering")
def metricas_clustering():
    """Métricas del modelo de clustering (JSON)."""
    return jsonify(_metricas_svc.get_clustering_metrics())


# ════════════════════════════════════════════════════════════════════════════════
# HISTORIAL
# ════════════════════════════════════════════════════════════════════════════════
@historial_bp.route("/")
def historial():
    """Vista del historial de predicciones."""
    predictions = _historial_svc.get_all()
    return render_template("historial.html", predictions=predictions)


@historial_bp.route("/data")
def historial_data():
    """Historial en JSON."""
    n = request.args.get("n", 50, type=int)
    return jsonify(_historial_svc.get_recent(n))


@historial_bp.route("/clear", methods=["POST"])
def historial_clear():
    """Borra el historial de predicciones."""
    _historial_svc.clear()
    return jsonify({"success": True, "message": "Historial borrado."})


# ════════════════════════════════════════════════════════════════════════════════
# API UTILITARIA
# ════════════════════════════════════════════════════════════════════════════════
@api_bp.route("/autocomplete")
def autocomplete():
    """Datos para autocompletado de formularios."""
    return jsonify(_eda_svc.get_autocomplete_data())


@api_bp.route("/status")
def status():
    """Estado del sistema: disponibilidad de modelos y dataset."""
    return jsonify(_metricas_svc.get_system_status())
