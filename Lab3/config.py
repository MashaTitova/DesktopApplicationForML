"""Общие константы проекта: пути, модели, описание признаков."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Пауза перед ML-вызовом в фоновом потоке, сек.
# Поставьте 2.0, чтобы убедиться, что интерфейс не блокируется (задание 4), затем верните 0.
DEBUG_DELAY = 0.0

MODELS = {
    "Логистическая регрессия": MODELS_DIR / "logreg.joblib",
    "KNN": MODELS_DIR / "knn.joblib",
}

# Порядок признаков обязан совпадать с порядком столбцов X при обучении
FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
NUMERIC_COLUMNS = {"Age", "SibSp", "Parch", "Fare"}
