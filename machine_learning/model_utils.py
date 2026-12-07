"""Interfejs predykcji i adapter zapisanego potoku scikit-learn"""

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "heart_disease_pipeline.joblib"


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    """Metoda wczytuje zapisany potok z pliku za pomocą joblib"""
    return joblib.load(model_path)


class PredictionModel(ABC):
    """Określa metody modelu używane przez serwis predykcji"""

    @abstractmethod
    def predict(self, data: pd.DataFrame) -> int:
        """Metoda zwraca przewidzianą klasę dla pierwszego wiersza danych"""

    @abstractmethod
    def predict_probability(self, data: pd.DataFrame) -> float:
        """Metoda zwraca prawdopodobieństwo klasy 1 dla pierwszego wiersza danych"""


class HeartDiseaseModel(PredictionModel):
    """Adapter potoku scikit-learn zwracający pojedyncze wartości z tablic wyników"""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self._model_path = Path(model_path)
        self.load()

    def load(self) -> None:
        """Metoda wczytuje potok z pliku i przechowuje go w obiekcie"""
        self._pipeline = load_model(self._model_path)

    def predict(self, data: pd.DataFrame) -> int:
        return int(self._pipeline.predict(data)[0])

    def predict_probability(self, data: pd.DataFrame) -> float:
        # W zapisanym modelu kolejność klas to [0, 1]
        return float(self._pipeline.predict_proba(data)[0][1])
