"""Servicio de inferencia: une preprocesamiento, características y modelo guardado."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from src.feature_extractor import FeatureExtractor
from src.image_preprocessor import ImagePreprocessor


@dataclass(frozen=True)
class Analysis:
    prediction: int
    score: float            # evidencia de deterioro: positiva si predice deteriorada
    score_name: str
    processed: dict
    features: np.ndarray    # (1, n_características)
    artifact: dict

    @property
    def is_anomaly_model(self):
        return self.artifact['method'] == 'Anomaly'


class FruitAnalyzer:
    """Clasifica imágenes nuevas con los modelos entrenados, sin volver a ajustarlos."""

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.extractor = FeatureExtractor()
        self._load = lru_cache(maxsize=None)(joblib.load)

    def available(self, fruit, role='selected'):
        return (self.model_dir / f'{fruit}_{role}.joblib').exists()

    def artifact(self, fruit, role):
        return self._load(self.model_dir / f'{fruit}_{role}.joblib')

    def explorer(self, fruit):
        """PCA exploratorio y el preprocesamiento con que fue ajustado."""
        data = self._load(self.model_dir / f'{fruit}_explorer.joblib')
        return data['explorer'], data['mode']

    def features(self, image, mode, size, dark_factor=0.65):
        processed = ImagePreprocessor(size, dark_factor).process(image, mode)
        return processed, self.extractor.extract(processed).reshape(1, -1)

    def analyze(self, image, fruit, role='selected', threshold=None):
        """threshold reemplaza el umbral calibrado; solo aplica al detector de anomalías."""
        artifact = self.artifact(fruit, role)
        processed, X = self.features(image, artifact['mode'], artifact['size'])
        model = artifact['model']
        if artifact['method'] == 'Anomaly':
            limit = model.threshold_ if threshold is None else threshold
            score = float(model.score_samples(X)[0]) - limit
            prediction, name = int(score > 0), 'Error de reconstrucción menos umbral'
        else:
            prediction = int(model.predict(X)[0])
            if artifact['method'] == 'KNN':
                score, name = float(model.predict_proba(X)[0, 1]) - 0.5, 'Voto de vecinos menos 0,5'
            else:
                score, name = float(model.decision_function(X)[0]), 'Distancia al margen SVM'
        return Analysis(prediction, score, name, processed, X, artifact)
