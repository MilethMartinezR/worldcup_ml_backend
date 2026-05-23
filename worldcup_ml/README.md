## Descripción
WorldCup ML es un proyecto Python de Machine Learning para analizar partidos de la Copa Mundial, entrenar un modelo supervisado de predicción de resultados, entrenar un modelo no supervisado de clustering por estadios y exponer una aplicación web Flask para exploración, predicción e historial.

## Estructura del proyecto
```text
worldcup_ml/
├── README.md                     # Guía de instalación, entrenamiento y ejecución
├── requirements.txt              # Dependencias fijadas con versiones exactas
├── config.py                     # Constantes y rutas centralizadas del proyecto
├── run.py                        # Entry point de la aplicación web Flask
├── train_all.py                  # Orquestador para entrenar ambos modelos
├── app/
│   ├── __init__.py               # Factory de Flask
│   ├── controllers/routes.py      # Blueprints y endpoints HTTP
│   ├── domain/entities.py        # Entidades de dominio
│   ├── domain/ml_services.py     # Servicios de ML de dominio
│   ├── persistence/repositories.py# Acceso a dataset, modelos e historial
│   └── services/app_services.py  # Servicios de aplicación
├── pipelines/
│   ├── predict.py                # Inferencia supervisada y clustering
│   ├── train_supervised.py       # Entrenamiento del Random Forest
│   └── train_clustering.py       # Entrenamiento del K-Means
├── tools/
│   └── create_augmented_dataset.py # Genera el CSV aumentado con partidos espejados
├── utils/
│   └── data_utils.py             # Limpieza de datos y features compartidas
├── data/                         # CSVs históricos y predicciones
├── models/                       # Pipelines serializados y metadatos JSON
├── static/                       # CSS, JS y recursos estáticos
└── templates/                    # Vistas HTML de Flask
```

## Requisitos del sistema
- Python 3.10 o superior
- `pip`
- Acceso a un terminal en Windows `cmd` o en Linux/macOS `bash`

## Instalación
### Windows (cmd)
```bat
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux/macOS (bash)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Reproducción del entrenamiento paso a paso
### Windows (cmd)
```bat
.\.venv\Scripts\activate
python tools\create_augmented_dataset.py
python train_all.py --data data\WorldCupMatches.csv
```

### Linux/macOS (bash)
```bash
source .venv/bin/activate
python tools/create_augmented_dataset.py
python train_all.py --data data/WorldCupMatches.csv
```

Si quieres entrenar solo un modelo:
```bat
python pipelines\train_supervised.py --data data\WorldCupMatches.csv
python pipelines\train_clustering.py --data data\WorldCupMatches.csv
```

```bash
python pipelines/train_supervised.py --data data/WorldCupMatches.csv
python pipelines/train_clustering.py --data data/WorldCupMatches.csv
```

## Ejecución de la aplicación web
### Windows (cmd)
```bat
.\.venv\Scripts\activate
python run.py --data data\WorldCupMatches.csv --host 127.0.0.1 --port 5000
```

### Linux/macOS (bash)
```bash
source .venv/bin/activate
python run.py --data data/WorldCupMatches.csv --host 127.0.0.1 --port 5000
```

Luego abre `http://127.0.0.1:5000` en el navegador.

## Comandos CLI disponibles
```bat
python pipelines\train_supervised.py --help
python pipelines\train_clustering.py --help
python pipelines\predict.py --help
python train_all.py --help
python run.py --help
```

```bash
python pipelines/train_supervised.py --help
python pipelines/train_clustering.py --help
python pipelines/predict.py --help
python train_all.py --help
python run.py --help
```

## Descripción de los modelos
- Modelo supervisado: `RandomForestClassifier` con preprocesamiento de variables categóricas y numéricas para predecir `win`, `draw` o `loss` desde la perspectiva del equipo local.
- Modelo no supervisado: `KMeans` con escalado previo para agrupar estadios según comportamiento histórico, asistencia y distribución de goles.

## Notas sobre los datos
- El dataset base esperado es `data/WorldCupMatches.csv`.
- Si existe `data/WorldCupMatches_augmented.csv`, la aplicación puede usarlo para enriquecer el entrenamiento y algunas vistas.
- Las rutas de archivos y nombres de artefactos están centralizados en `config.py`.
- Para reproducibilidad, el proyecto usa `random_state=42` en los puntos donde hay aleatoriedad.
- Las predicciones e historiales se guardan localmente en `data/predicciones_historial.csv`.
- Python recomendado para este proyecto: 3.10+.
- Comando exacto para crear el entorno virtual:
  - Windows: `python -m venv .venv`
  - Linux/macOS: `python3 -m venv .venv`