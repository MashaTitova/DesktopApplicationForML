"""Загрузка обученной модели из joblib-артефакта. Без зависимостей от GUI."""
import joblib


def load_model(path):
    """Загружает сериализованный pipeline"""
    return joblib.load(path)
