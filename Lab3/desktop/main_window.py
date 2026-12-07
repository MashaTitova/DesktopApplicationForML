"""Главное окно приложения. Вся работа с ML - через сигналы и слоты."""
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QLabel,
    QLineEdit, QPushButton, QComboBox, QProgressBar,
)

import config
from services.prediction_service import PredictionService
from desktop.worker import PredictWorker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Titanic: предсказание выживания")
        self.resize(520, 320)

        self.service = PredictionService()
        self.worker = None  

        self._build_ui()
        self._connect_signals()

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setSpacing(10)

        self.model_combo = QComboBox()
        self.model_combo.addItems(config.MODELS.keys())

        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText(
            "Признаки через запятую: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked"
        )
        self.input_edit.setText("3, male, 22.0, 1, 0, 7.25, S") 

        self.predict_button = QPushButton("Предсказать")
        self.clear_button = QPushButton("Очистить")

        self.result_label = QLabel("Результат появится здесь")
        self.result_label.setWordWrap(True)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Вероятность выживания: %p%")

        for w in (self.model_combo, self.input_edit,
                  self.predict_button, self.clear_button,
                  self.result_label, self.progress_bar):
            layout.addWidget(w)
        self.setCentralWidget(central)

    def _connect_signals(self):
        self.predict_button.clicked.connect(self.on_predict_clicked)
        self.clear_button.clicked.connect(self.on_clear_clicked)
        self.model_combo.currentIndexChanged.connect(self.on_model_changed)

    def on_predict_clicked(self):
        if self.worker is not None:  
            return

        self.predict_button.setEnabled(False)
        self.result_label.setText("Вычисление...")

        self.worker = PredictWorker(self.service, self.input_edit.text())
        self.worker.finished_ok.connect(self.on_success)
        self.worker.probability.connect(self.on_probability)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def on_success(self, text):
        self.result_label.setText(text)

    def on_probability(self, proba):
        self.progress_bar.setValue(int(round(proba * 100)))

    def on_error(self, message):
        self.result_label.setText(f"Ошибка: {message}")
        self.progress_bar.setValue(0)

    def _on_worker_finished(self):
        self.predict_button.setEnabled(True)
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None

    def on_clear_clicked(self):
        self.input_edit.clear()
        self.result_label.setText("Результат появится здесь")
        self.progress_bar.setValue(0)

    def on_model_changed(self, *_):
        try:
            self.service.set_model(self.model_combo.currentText())
            self.result_label.setText(
                f"Модель: {self.model_combo.currentText()}. Результат появится здесь"
            )
        except Exception as exc:
            self.result_label.setText(f"Не удалось загрузить модель: {exc}")
