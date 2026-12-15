import cv2
import numpy as np


class ImagePreprocessor:
    def __init__(self, size=128):
        self.size = size

    @staticmethod
    def read(path):
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    def process(self, image, segmented=True):
        if image is None or image.size == 0:
            raise ValueError('Imagen inválida.')
        h, w = image.shape[:2]
        scale = self.size / max(h, w)
        resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        h, w = resized.shape[:2]
        canvas = np.full((self.size, self.size, 3), 255, dtype=np.uint8)
        y, x = (self.size-h)//2, (self.size-w)//2
        canvas[y:y+h, x:x+w] = resized
        valid = np.zeros(canvas.shape[:2], dtype=np.uint8)
        valid[y:y+h, x:x+w] = 255
        hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask = valid.copy()
        fallback = False
        if segmented:
            # Heurística para fotografías con fondo claro; no es un segmentador general.
            candidate = (((hsv[:, :, 1] > 35) | (hsv[:, :, 2] < 205)) & (valid > 0))
            candidate = candidate.astype(np.uint8) * 255
            kernel = np.ones((3, 3), np.uint8)
            candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
            candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=2)
            contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                mask = np.zeros_like(valid)
                cv2.drawContours(mask, [largest], -1, 255, cv2.FILLED)
                mask = cv2.bitwise_and(mask, valid)
            else:
                mask = np.zeros_like(valid)
            if np.count_nonzero(mask) < 0.05 * np.count_nonzero(valid):
                mask = valid.copy()
                fallback = True
        # Región oscura relativa: indicador visual, no máscara de deterioro real.
        values = hsv[:, :, 2][mask > 0]
        threshold = min(100.0, float(np.median(values)) * 0.65)
        dark = ((hsv[:, :, 2] < threshold) & (mask > 0)).astype(np.uint8) * 255
        return {'bgr': canvas, 'hsv': hsv, 'gray': gray, 'mask': mask,
                'dark': dark, 'fallback': fallback}
