import cv2
import numpy as np


class ImagePreprocessor:
    """Normaliza la imagen, separa la fruta del fondo y marca posibles manchas."""

    KERNEL = np.ones((3, 3), np.uint8)
    MIN_AREA = 0.05          # fracción mínima de la imagen que debe ocupar la fruta
    BLACK_LEVEL = 14         # nivel máximo del relleno negro de imágenes rotadas

    def __init__(self, size=128, dark_factor=0.65):
        self.size = size
        self.dark_factor = dark_factor

    @staticmethod
    def read(path):
        # imdecode admite rutas con tildes en Windows; imread no.
        try:
            return ImagePreprocessor.decode(np.fromfile(str(path), dtype=np.uint8))
        except OSError:
            return None

    @staticmethod
    def decode(buffer):
        data = np.frombuffer(buffer, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None

    def process(self, image, mode='hsv'):
        if image is None or image.size == 0:
            raise ValueError('Imagen inválida.')
        canvas, valid = self._resize(image)
        if mode == 'hsv_enhanced':
            canvas = self._enhance(canvas)
        hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, fallback = valid, False
        if mode != 'whole':
            content = cv2.bitwise_and(valid, cv2.bitwise_not(self._black_border(canvas, valid)))
            candidate = self._otsu(hsv, content) if mode == 'otsu' else self._threshold(hsv, content)
            mask, fallback = self._largest_region(candidate, content)
        return {'bgr': canvas, 'hsv': hsv, 'gray': gray, 'mask': mask, 'fallback': fallback,
                **self._spots(hsv, mask)}

    def _resize(self, image):
        """Escala sin deformar y centra sobre un lienzo blanco."""
        h, w = image.shape[:2]
        scale = self.size / max(h, w)
        resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        h, w = resized.shape[:2]
        y, x = (self.size - h) // 2, (self.size - w) // 2
        canvas = np.full((self.size, self.size, 3), 255, dtype=np.uint8)
        valid = np.zeros((self.size, self.size), dtype=np.uint8)
        canvas[y:y+h, x:x+w] = resized
        valid[y:y+h, x:x+w] = 255
        return canvas, valid

    @staticmethod
    def _enhance(canvas):
        """Mediana contra ruido impulsivo y CLAHE contra iluminación irregular."""
        hsv = cv2.cvtColor(cv2.medianBlur(canvas, 3), cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = cv2.createCLAHE(2.0, (4, 4)).apply(hsv[:, :, 2])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _black_border(self, canvas, valid):
        """Relleno negro conectado al borde: artefacto de rotaciones y traslaciones."""
        black = ((canvas.max(axis=2) <= self.BLACK_LEVEL) & (valid > 0)).astype(np.uint8)
        count, regions = cv2.connectedComponents(black, connectivity=4)
        if count == 1:
            return np.zeros_like(valid)
        ys, xs = np.flatnonzero(valid.any(axis=1)), np.flatnonzero(valid.any(axis=0))
        edges = np.concatenate([regions[ys[[0, -1]]].ravel(), regions[:, xs[[0, -1]]].ravel()])
        touching = np.setdiff1d(edges, [0])
        border = np.isin(regions, touching).astype(np.uint8) * 255
        return cv2.dilate(border, self.KERNEL)

    @staticmethod
    def _threshold(hsv, content):
        colored = (hsv[:, :, 1] > 35) | (hsv[:, :, 2] < 205)
        return (colored & (content > 0)).astype(np.uint8) * 255

    @staticmethod
    def _otsu(hsv, content):
        saturation = hsv[:, :, 1]
        values = saturation[content > 0]
        if values.size == 0:
            return np.zeros_like(content)
        level, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return ((saturation > level) & (content > 0)).astype(np.uint8) * 255

    def _largest_region(self, candidate, content):
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, self.KERNEL)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, self.KERNEL, iterations=2)
        contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(content)
        if contours:
            cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
            mask = cv2.bitwise_and(mask, content)
        if np.count_nonzero(mask) < self.MIN_AREA * mask.size:
            # Sin región confiable se analiza todo el contenido y se informa al usuario.
            return (content if content.any() else np.full_like(content, 255)), True
        return mask, False

    def _spots(self, hsv, mask):
        """Regiones candidatas a deterioro. Son heurísticas, no máscaras validadas."""
        h, s, v = cv2.split(hsv)
        inside = mask > 0
        median = float(np.median(v[inside]))
        rules = {
            'dark': v < min(100.0, median * self.dark_factor),
            'brown': (h >= 4) & (h <= 24) & (s > 50) & (v >= 40) & (v < 150),
            'mold': (s < 70) & (v > 90) & (v < 235),
        }
        return {name: cv2.morphologyEx((rule & inside).astype(np.uint8) * 255,
                                       cv2.MORPH_OPEN, self.KERNEL)
                for name, rule in rules.items()}
