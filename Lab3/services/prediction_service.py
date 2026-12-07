"""Сервисный слой: разбор ввода пользователя и формирование ответа.
"""
import config
from ml.predictor import Predictor


class PredictionService:
    """Хранит текущий Predictor и превращает строку ввода в результат."""

    def __init__(self):
        self._predictor = None

    def set_model(self, display_name):
        """Переключает модель по имени из config.MODELS."""
        try:
            model_path = config.MODELS[display_name]
        except KeyError:
            raise ValueError(f"Неизвестная модель: {display_name!r}")
        self._predictor = Predictor(model_path)

    def parse_features(self, raw):
        parts = [p.strip() for p in raw.split(",")]

        if not raw.strip() or all(p == "" for p in parts):
            raise ValueError("Пустая строка. Введите признаки через запятую.")

        expected = len(config.FEATURE_COLUMNS)
        if len(parts) != expected:
            raise ValueError(
                f"Ожидалось {expected} признаков "
                f"({', '.join(config.FEATURE_COLUMNS)}), получено {len(parts)}"
            )

        values = []
        for name, part in zip(config.FEATURE_COLUMNS, parts):
            if name in config.NUMERIC_COLUMNS:
                try:
                    values.append(float(part))
                except ValueError:
                    raise ValueError(
                        f"Признак '{name}' должен быть числом, получено: '{part}'"
                    )
            else:
                values.append(part)
        return values

    def run(self, raw_features):
        """Разбирает ввод, делает предсказание и формирует текст результата.

        Возвращает dict: {"text": str, "proba": float | None}.
        ValueError при некорректном вводе.
        """
        if self._predictor is None:
            self.set_model(next(iter(config.MODELS)))

        features = self.parse_features(raw_features)
        result = self._predictor.predict(features)

        survived = result["prediction"]
        text = f"Прогноз: {'ВЫЖИВЕТ' if survived == 1 else 'НЕ выживет'} ({survived})"
        if result["proba"] is not None:
            text += f" | Вероятность выживания: {result['proba']:.1%}"
        return {"text": text, "proba": result["proba"]}
