"""Constantes y parámetros compartidos por la experimentación y la aplicación."""
from dataclasses import dataclass

FRUITS = {'apples': 'Manzana', 'banana': 'Plátano', 'oranges': 'Naranja'}
LABELS = {0: 'Fresca', 1: 'Deteriorada'}
MODES = {
    'whole': 'Imagen completa',
    'hsv': 'Segmentación HSV',
    'otsu': 'Segmentación Otsu',
    'hsv_enhanced': 'Mediana + CLAHE + HSV',
}
METHODS = {'KNN': 'KNN', 'SVM': 'SVM', 'Anomaly': 'Anomalías PCA'}
ROLES = {
    'selected': 'Modelo seleccionado',
    'baseline': 'Supervisado sin PCA',
    'supervised_pca': 'Supervisado con PCA',
    'anomaly': 'Detección de anomalías',
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Espacio de búsqueda. Se evalúa completo para cada tipo de fruta."""
    size: int = 128
    seed: int = 42
    modes: tuple = tuple(MODES)
    # Se evalúa como referencia, pero no es elegible: podría clasificar por el fondo.
    reference_modes: tuple = ('whole',)
    supervised: tuple = (('KNN', (3, 5, 9)), ('SVM', (1, 10)))
    variances: tuple = (0.80, 0.90, 0.95)
    quantiles: tuple = (0.90, 0.95, 0.99)
    component_grid: tuple = (1, 2, 3, 5, 8, 12, 20, 30, 45, 60)
    bootstrap: int = 1000
    samples_per_class: int = 6
