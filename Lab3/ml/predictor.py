import pandas as pd

from ml.model_loader import load_model
import config


class Predictor:
    """Загружает pipeline и делает предсказание по списку признаков."""

    def __init__(self, model_path):
        self.model_path = model_path
        self._model = load_model(model_path)

        # Проверяем, что модель обучена на том же числе признаков,
        # которое ожидает приложение
        n_features = getattr(self._model, "n_features_in_", None)
        if n_features is not None and n_features != len(config.FEATURE_COLUMNS):
            raise ValueError(
                f"Модель ожидает {n_features} признаков, "
                f"а приложение передаёт {len(config.FEATURE_COLUMNS)}"
            )

    def predict(self, features):
        """features: список значений в порядке config.FEATURE_COLUMNS.

        Возвращает dict с ключами:
          prediction - предсказанный класс (0/1);
          proba      - вероятность класса 1 или None, если модель не умеет.
        """
        row = pd.DataFrame([features], columns=config.FEATURE_COLUMNS)
        self._check_categories(row)

        prediction = int(self._model.predict(row)[0])

        proba = None
        if hasattr(self._model, "predict_proba"):
            proba = float(self._model.predict_proba(row)[0][1])

        return {"prediction": prediction, "proba": proba}

    def _check_categories(self, row):
        """Сверяет категориальные значения со списком категорий из OneHotEncoder.
        """
        try:
            preprocessor = self._model.named_steps["preprocessor"]
        except (AttributeError, KeyError):
            return 

        for name, transformer, columns in getattr(preprocessor, "transformers_", []):
            if name != "cat":
                continue
            categories = getattr(transformer, "categories_", None)
            if categories is None:
                return
            for col, allowed in zip(columns, categories):
                value = row[col].iloc[0]
                if value not in allowed and str(value) not in allowed:
                    options = ", ".join(map(str, allowed))
                    raise ValueError(
                        f"Недопустимое значение '{value}' для признака '{col}'. "
                        f"Допустимые варианты: {options}"
                    )
