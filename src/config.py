from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"

RANDOM_SEED: int = 42

# Model hyperparameters
REGRESSION_KNN_K_VALUES = [3, 5, 11, 21]
CLASSIFICATION_KNN_K_VALUES = [3, 5, 11, 21]
DT_MAX_DEPTH = 6
DT_MIN_SAMPLES_LEAF = 5

# Cross-validation settings
CV_FOLDS = 5
