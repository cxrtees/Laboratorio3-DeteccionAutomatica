import cv2
import numpy as np
from skimage.feature import local_binary_pattern


class FeatureExtractor:
    @staticmethod
    def names():
        names = [f'{channel}_hist_{i:02}' for channel in ('H', 'S', 'V') for i in range(16)]
        names += [f'{channel}_{stat}' for channel in ('H', 'S', 'V') for stat in ('mean', 'std')]
        names += [f'LBP_{i}' for i in range(10)]
        return names + ['gray_mean', 'gray_std', 'dark_fraction']

    @staticmethod
    def histogram(values, bins, limits):
        hist = np.histogram(values, bins=bins, range=limits)[0].astype(float)
        return hist / max(hist.sum(), 1)

    def extract(self, processed):
        hsv, gray = processed['hsv'], processed['gray']
        mask = processed['mask'] > 0
        channels = [hsv[:, :, i][mask] for i in range(3)]
        hist = [self.histogram(v, 16, (0, limit)) for v, limit in zip(channels, (180, 256, 256))]
        stats = [value for v, limit in zip(channels, (180, 255, 255))
                 for value in (v.mean()/limit, v.std()/limit)]
        # Excluir el contorno de la máscara para evitar textura artificial del fondo.
        interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if not interior.any():
            interior = mask
        lbp = local_binary_pattern(gray, 8, 1, method='uniform')
        texture = self.histogram(lbp[interior], 10, (0, 10))
        extra = [gray[mask].mean()/255, gray[mask].std()/255,
                 np.count_nonzero(processed['dark']) / np.count_nonzero(mask)]
        return np.concatenate([*hist, stats, texture, extra]).astype(np.float64)
