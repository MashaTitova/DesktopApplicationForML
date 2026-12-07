"""Фоновый поток для ML-вызова. ML выполняется здесь, а не в GUI-потоке."""
import time

from PySide6.QtCore import QThread, Signal

import config
from services.prediction_service import PredictionService


class PredictWorker(QThread):
    finished_ok = Signal(str)      
    probability = Signal(float)    
    failed = Signal(str)         

    def __init__(self, service: PredictionService, raw_features: str, parent=None):
        super().__init__(parent)
        self._service = service
        self._raw_features = raw_features

    def run(self):
        if config.DEBUG_DELAY > 0:
            time.sleep(config.DEBUG_DELAY)

        try:
            result = self._service.run(self._raw_features)
        except Exception as exc:
            self.failed.emit(str(exc))
            return

        if result["proba"] is not None:
            self.probability.emit(float(result["proba"]))
        self.finished_ok.emit(result["text"])
