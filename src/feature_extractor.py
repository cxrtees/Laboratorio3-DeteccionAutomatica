import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


class FeatureExtractor:
    """Convierte una imagen procesada en un vector de color, textura y manchas."""

    GLCM = ('contrast', 'homogeneity', 'energy', 'correlation')
    SPOTS = ('dark', 'brown', 'mold')
    LEVELS = 32
    MIN_SPOT = 6  # píxeles

    @classmethod
    def names(cls):
        names = [f'{channel}_hist_{i:02}' for channel in 'HSV' for i in range(16)]
        names += [f'{channel}_{stat}' for channel in 'HSV' for stat in ('mean', 'std')]
        names += [f'LBP_{i}' for i in range(10)]
        names += [f'GLCM_{prop}' for prop in cls.GLCM]
        names += ['gray_mean', 'gray_std']
        names += [f'{spot}_fraction' for spot in cls.SPOTS]
        return names + ['spot_count', 'spot_largest']

    @staticmethod
    def family(name):
        """Familia a la que pertenece una característica, para agrupar resultados."""
        if name.startswith(('LBP', 'GLCM')):
            return 'Textura'
        if 'spot' in name or 'fraction' in name:
            return 'Manchas'
        return 'Color e intensidad'

    @staticmethod
    def histogram(values, bins, limits):
        hist = np.histogram(values, bins=bins, range=limits)[0].astype(float)
        return hist / max(hist.sum(), 1)

    def extract(self, processed):
        mask = processed['mask'] > 0
        return np.concatenate([self._color(processed['hsv'], mask),
                               self._texture(processed['gray'], mask),
                               self._intensity(processed['gray'][mask]),
                               self._spots(processed, mask)]).astype(np.float64)

    def _color(self, hsv, mask):
        limits = (180, 256, 256)
        channels = [hsv[:, :, i][mask] for i in range(3)]
        hist = [self.histogram(v, 16, (0, limit)) for v, limit in zip(channels, limits)]
        stats = [f(v) / limit for v, limit in zip(channels, limits) for f in (np.mean, np.std)]
        return np.concatenate([*hist, stats])

    def _texture(self, gray, mask):
        # Se excluye el contorno para no medir la textura artificial del borde.
        interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if not interior.any():
            interior = mask
        lbp = self.histogram(local_binary_pattern(gray, 8, 1, method='uniform')[interior], 10, (0, 10))
        # El nivel 0 se reserva al fondo y se descarta de la matriz de coocurrencia.
        levels = np.where(interior, gray.astype(int) * self.LEVELS // 256 + 1, 0).astype(np.uint8)
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        matrix = graycomatrix(levels, [1], angles, levels=self.LEVELS + 1, symmetric=True)[1:, 1:]
        matrix = matrix / np.maximum(matrix.sum(axis=(0, 1), keepdims=True), 1)
        return np.concatenate([lbp, [graycoprops(matrix, prop).mean() for prop in self.GLCM]])

    @staticmethod
    def _intensity(values):
        return [values.mean() / 255, values.std() / 255]

    def _spots(self, processed, mask):
        area = np.count_nonzero(mask)
        fractions = [np.count_nonzero(processed[name]) / area for name in self.SPOTS]
        union = np.bitwise_or.reduce([processed[name] for name in self.SPOTS])
        _, _, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        areas = areas[areas >= self.MIN_SPOT]
        return [*fractions, areas.size, areas.max(initial=0) / area]
