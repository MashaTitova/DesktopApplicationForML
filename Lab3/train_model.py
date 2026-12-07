"""Обучение моделей Titanic и сохранение в models/.

Запуск: python train_model.py (из корня ml_app), рядом должен лежать Titanic-Dataset.csv
"""
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

import config
import os

# 1. Загрузка и подготовка данных
df = pd.read_csv("Titanic-Dataset.csv")
df = df.drop(["Cabin", "Ticket", "Name", "PassengerId"], axis=1)
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.dropna()
df["Pclass"] = df["Pclass"].astype(str)

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numeric_features = ["Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Pclass", "Sex", "Embarked"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
    ]
)

# 2. Логистическая регрессия + подбор C через GridSearchCV
logreg_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])

param_grid_lr = {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000]}
grid_lr = GridSearchCV(logreg_pipeline, param_grid_lr, cv=5, scoring="f1", n_jobs=-1)
grid_lr.fit(X_train, y_train)

# 3. KNN + подбор параметров 
knn_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", KNeighborsClassifier()),
])
param_grid_knn = {
    "clf__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21],
    "clf__weights": ["uniform", "distance"],
}
grid_knn = GridSearchCV(knn_pipeline, param_grid_knn, cv=5, scoring="f1", n_jobs=-1)
grid_knn.fit(X_train, y_train)

# 4. Метрики и сохранение 
os.makedirs(config.MODELS_DIR, exist_ok=True)
joblib.dump(grid_lr.best_estimator_, config.MODELS["Логистическая регрессия"])
joblib.dump(grid_knn.best_estimator_, config.MODELS["KNN"])

y_pred_lr = grid_lr.predict(X_test)
y_pred_knn = grid_knn.predict(X_test)

print("СРАВНЕНИЕ МОДЕЛЕЙ")
print(f"{'Модель':<25} | {'Accuracy':<10} | {'F1-score':<10}")
for name, model, y_pred in [
    ("Логистическая регрессия", grid_lr, y_pred_lr),
    ("KNN", grid_knn, y_pred_knn),
]:
    print(
        f"{name:<25} | {accuracy_score(y_test, y_pred):<10.4f} | "
        f"{f1_score(y_test, y_pred):<10.4f} | best params: {model.best_params_}"
    )

print(f"\nСохранено: {config.MODELS['Логистическая регрессия']}")
print(f"Сохранено: {config.MODELS['KNN']}")
