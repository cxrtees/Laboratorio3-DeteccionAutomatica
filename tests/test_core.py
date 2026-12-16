"""Pruebas rápidas de los componentes: python -m pytest"""
import cv2
import numpy as np
import pandas as pd
import pytest

from src.config import MODES
from src.dataset_loader import DatasetLoader
from src.evaluation import bootstrap_f1, metrics
from src.feature_extractor import FeatureExtractor
from src.image_preprocessor import ImagePreprocessor
from src.models import PCAAnomalyDetector, PCAExplorer, supervised_model


@pytest.fixture
def fruit_image():
    """Círculo rojo con una mancha parda sobre fondo blanco."""
    image = np.full((200, 260, 3), 255, np.uint8)
    cv2.circle(image, (130, 100), 70, (30, 30, 200), -1)
    cv2.circle(image, (150, 110), 18, (30, 60, 100), -1)
    return image


@pytest.mark.parametrize('name', ['rotated_by_15_Screen Shot 1.png', 'vertical_flip_Screen Shot 1.png',
                                  'saltandpepper_Screen Shot 1.png', 'translation_Screen Shot 1.png'])
def test_augmented_copies_share_base_name(name):
    assert DatasetLoader.base_name(name) == DatasetLoader.base_name('Screen Shot 1.png')


def test_partition_keeps_photographs_together():
    df = pd.DataFrame([{'fruit': 'apples', 'label': label, 'group': f'{label}/{g}', 'original_split': 'train'}
                       for label in (0, 1) for g in range(30) for _ in range(4)])
    result = DatasetLoader('.').partition(df)
    assert result.groupby('group').split.nunique().max() == 1
    assert set(result.split) == {'train', 'validation', 'test'}


@pytest.mark.parametrize('mode', MODES)
def test_features_are_finite(fruit_image, mode):
    vector = FeatureExtractor().extract(ImagePreprocessor().process(fruit_image, mode))
    assert vector.shape == (len(FeatureExtractor.names()),)
    assert np.isfinite(vector).all()


def test_segmentation_isolates_fruit_and_spot(fruit_image):
    processed = ImagePreprocessor().process(fruit_image, 'hsv')
    expected = np.pi * 70 ** 2 * (128 / 260) ** 2
    assert np.count_nonzero(processed['mask']) == pytest.approx(expected, rel=.1)
    assert processed['brown'].any()


def test_black_rotation_corners_are_not_fruit(fruit_image):
    fruit_image[:25] = 0
    mask = ImagePreprocessor().process(fruit_image, 'hsv')['mask']
    assert not mask[:28].any()
    assert mask[64].any()


@pytest.mark.parametrize('value', [0, 255])
def test_blank_image_falls_back(value):
    processed = ImagePreprocessor().process(np.full((50, 80, 3), value, np.uint8), 'hsv')
    assert processed['fallback'] and processed['mask'].any()


def test_models_separate_simple_classes():
    rng = np.random.default_rng(0)
    X, y = np.vstack([rng.normal(0, 1, (60, 10)), rng.normal(6, 1, (60, 10))]), np.repeat([0, 1], 60)
    for model in (supervised_model('KNN', 3), supervised_model('SVM', 1, .9), PCAAnomalyDetector(.8)):
        assert metrics(y, model.fit(X, y).predict(X))['f1'] > .9
    explorer = PCAExplorer().fit(X, range(10))
    assert np.allclose(explorer.reconstruct(X, 10), X)


def test_bootstrap_interval_contains_score():
    y, predicted = np.tile([0, 1], 50), np.tile([0, 1, 1, 1], 25)
    interval = bootstrap_f1(y, predicted, np.arange(100))
    assert interval['f1_low'] <= metrics(y, predicted)['f1'] <= interval['f1_high']
