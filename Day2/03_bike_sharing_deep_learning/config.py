from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

DATA_PATH = PROJECT_DIR / "data" / "hour.csv"

OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
RESULT_DIR = OUTPUT_DIR / "results"

RANDOM_STATE = 42

DATE_COL = "dteday"
TARGET_COL = "cnt"

NUMERIC_FEATURES = [
    "temp",
    "hum",
    "windspeed",
]

CATEGORICAL_FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
]

EXCLUDED_FEATURES = [
    "atemp",
    "casual",
    "registered",
    "instant",
    "dteday",
]

SPECIAL_MISSING_VALUES = [-99, -99.9]

TRAIN_SIZE = 0.6
VALIDATION_SIZE = 0.2

BATCH_SIZE = 256
LEARNING_RATE = 0.001
EPOCHS = 200
PATIENCE = 20

HIDDEN_DIMS = [128, 64]
DROPOUT = 0.0
WEIGHT_DECAY = 0.0001
