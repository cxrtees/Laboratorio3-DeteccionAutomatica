"""Diagrama del pipeline construido con imágenes, matrices y modelos reales."""
from pathlib import Path
import json

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from src.config import FRUITS, LABELS, METHODS, MODES
from src.feature_extractor import FeatureExtractor
from src.image_preprocessor import ImagePreprocessor
from src.predictor import FruitAnalyzer

INK, MUTED, LINE = '#17372f', '#52645f', '#6f9187'
FRESH, ROTTEN = '#1b8a6b', '#d9641e'
SPOT_COLORS = {'mold': (42, 120, 214), 'brown': (240, 140, 20), 'dark': (214, 39, 40)}  # RGB


def spot_overlay(processed):
    """Imagen RGB con las regiones candidatas a deterioro coloreadas."""
    image = cv2.cvtColor(processed['bgr'], cv2.COLOR_BGR2RGB)
    for name, color in SPOT_COLORS.items():
        image[processed[name] > 0] = color
    return image


def masked_rgb(processed):
    """Imagen RGB en que el fondo descartado aparece gris."""
    image = cv2.cvtColor(processed['bgr'], cv2.COLOR_BGR2RGB)
    image[processed['mask'] == 0] = (205, 212, 209)
    return image


class PipelineDiagram:
    WIDTH, HEIGHT = 20, 15.2

    def __init__(self, results, models):
        self.results = Path(results)
        self.analyzer = FruitAnalyzer(models)
        self.samples = pd.read_csv(self.results / 'samples.csv')
        self.test = pd.read_csv(self.results / 'test_metrics.csv')
        self.images = [ImagePreprocessor.read(self.results / 'samples' / f) for f in self.samples.file]

    def draw(self, target, note=''):
        self.fig = plt.figure(figsize=(self.WIDTH, self.HEIGHT), facecolor='white')
        self.canvas = self._axes(0, 0, self.WIDTH, self.HEIGHT)
        self.canvas.set(xlim=(0, self.WIDTH), ylim=(self.HEIGHT, 0))
        self.canvas.axis('off')
        self._choose_example()
        self._text(0.5, 0.55, 'Pipeline metodológico de FrutiScan', 25, weight='bold')
        self._text(0.5, 1.0, f'Ejemplo real: {FRUITS[self.fruit].lower()} etiquetada como '
                   f'deteriorada. Las flechas indican el flujo de datos.', 13, MUTED)
        if note:
            self._text(19.5, .55, note, 13, '#b3261e', ha='right', weight='bold')
        self._data()
        self._preprocessing()
        self._features()
        self._pca()
        self._models()
        self._output()
        self.fig.savefig(target, dpi=120)
        plt.close(self.fig)

    # ---------- Utilidades de dibujo (coordenadas en pulgadas desde arriba) ----------
    def _axes(self, x, y, w, h):
        return self.fig.add_axes([x / self.WIDTH, 1 - (y + h) / self.HEIGHT,
                                  w / self.WIDTH, h / self.HEIGHT])

    def _text(self, x, y, text, size=11.5, color=INK, **kwargs):
        self.canvas.text(x, y, text, fontsize=size, color=color,
                         **{'va': 'center', 'linespacing': 1.45, **kwargs})

    def _box(self, x, y, w, h, title, color='#f4f8f6'):
        self.canvas.add_patch(FancyBboxPatch((x + .1, y + .1), w - .2, h - .2, fc=color, ec=LINE,
                                             lw=1.6, boxstyle='round,pad=0.1,rounding_size=0.15'))
        self._text(x + .2, y + .3, title, 14.5, weight='bold')

    def _arrow(self, start, end, label=None):
        self.canvas.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=22,
                                              lw=2.4, color=INK, shrinkA=0, shrinkB=0))
        if label:
            self._text(start[0] + .15, (start[1] + end[1]) / 2, label, 10.5, MUTED)

    def _image(self, x, y, side, image, caption=''):
        ax = self._axes(x, y, side, side)
        ax.imshow(image, cmap='gray', interpolation='nearest')
        ax.set(xticks=[], yticks=[])
        plt.setp(ax.spines.values(), color=LINE)
        self._text(x + side / 2, y + side + .1, caption, 10.5, MUTED, ha='center', va='top')

    @staticmethod
    def _clean(ax, xlabel='', ylabel=''):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=9, colors=MUTED)
        ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
        ax.set_ylabel(ylabel, fontsize=10, color=MUTED)

    # ---------- Contenido ----------
    def _choose_example(self):
        """Muestra deteriorada, bien clasificada y con manchas visibles."""
        best = -1
        for i, row in self.samples.iterrows():
            if row.kind != 'correct' or row.actual != 1:
                continue
            processed = ImagePreprocessor().process(self.images[i], 'hsv')
            spots = sum(np.count_nonzero(processed[n]) for n in SPOT_COLORS)
            fraction = spots / np.count_nonzero(processed['mask'])
            if best < fraction < 0.5:
                best, self.example, self.fruit = fraction, self.images[i], row.fruit
        if best < 0:
            self.example, self.fruit = self.images[0], self.samples.fruit[0]
        self.explorer, self.mode = self.analyzer.explorer(self.fruit)
        rows = self.samples[self.samples.fruit == self.fruit]
        self.matrix = np.vstack([self.analyzer.features(self.images[i], self.mode, 128)[1]
                                 for i in rows.index])
        self.matrix_labels = rows.actual.to_numpy()
        self.processed, self.vector = self.analyzer.features(self.example, self.mode, 128)

    def _data(self):
        self._box(.4, 1.4, 5.1, 4.1, '1 · Datos de entrada')
        correct = self.samples[self.samples.kind == 'correct']
        for (fruit, label), group in correct.groupby(['fruit', 'actual']):
            column = list(FRUITS).index(fruit)
            image = ImagePreprocessor().process(self.images[group.index[0]], 'whole')['bgr']
            self._image(.85 + column * 1.5, 1.95 + label * 1.4, 1.08,
                        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                        f'{FRUITS[fruit]} · {"det." if label else "fresca"}')
        catalog = pd.read_csv(self.results / 'catalog.csv')
        self._text(2.95, 5.1, f'{len(catalog):,} imágenes de {catalog.group.nunique():,} fotografías\n'
                   'Train 60 % · validación 20 % · test 20 %'.replace(',', '.'), 10.5, ha='center')
        self._arrow((5.5, 3.4), (6.0, 3.4))

    def _preprocessing(self):
        self._box(6.0, 1.4, 13.6, 4.1, '2 · Preprocesamiento y segmentación (OpenCV)')
        process = ImagePreprocessor().process
        enhanced = process(self.example, 'hsv_enhanced')
        rgb = lambda p: cv2.cvtColor(p['bgr'], cv2.COLOR_BGR2RGB)
        steps = [(cv2.cvtColor(self.example, cv2.COLOR_BGR2RGB), 'Original\nBGR, tamaño variable'),
                 (rgb(process(self.example, 'whole')), 'Redimensionada\n128 × 128 × 3'),
                 (rgb(enhanced), 'Mediana + CLAHE\nruido e iluminación'),
                 (self.processed['hsv'][:, :, 1], 'Canal S de HSV\nfruta frente a fondo'),
                 (self.processed['mask'], 'Máscara binaria\nmorfología + contorno'),
                 (spot_overlay(self.processed), 'Manchas candidatas\nmoho, pardo, oscuro')]
        for i, (image, caption) in enumerate(steps):
            x = 6.35 + i * 2.2
            self._image(x, 2.1, 1.8, image, caption)
            if i:
                self._arrow((x - .37, 3.0), (x - .04, 3.0))
        self._text(6.35, 5.1, 'Alternativas comparadas: ' + ' · '.join(MODES.values())
                   + f'.  Elegida para {FRUITS[self.fruit].lower()}: {MODES[self.mode]}.', 11)
        self._arrow((12.8, 5.5), (12.8, 6.0), 'píxeles dentro de la máscara')

    def _features(self):
        self._box(10.2, 6.0, 9.4, 4.0, '3 · Extracción de características (NumPy, LBP, GLCM)')
        names = FeatureExtractor.names()
        for i, (channel, color) in enumerate(zip('HSV', ('#2a78d6', '#9a5fc9', '#52645f'))):
            ax = self._axes(10.75, 6.75 + i * .72, 2.5, .5)
            ax.bar(range(16), self.vector[0, i * 16:(i + 1) * 16], color=color, width=.85)
            ax.set(xticks=[], yticks=[])
            self._clean(ax, ylabel=channel)
        self._text(12.0, 9.2, 'Histogramas HSV\n48 valores', 10.5, MUTED, ha='center')
        self._arrow((13.4, 7.8), (13.9, 7.8))
        ax = self._axes(14.1, 6.8, 5.1, 1.95)
        ax.imshow(np.clip(self.explorer.scaler.transform(self.matrix), -3, 3), cmap='PuOr_r',
                  aspect='auto', interpolation='nearest')
        ax.set(yticks=[], xticks=[0, 48, 54, 68, 70],
               xticklabels=['hist.', 'est.', 'textura', '', 'manchas'])
        self._clean(ax, ylabel='imágenes')
        self._text(16.65, 9.2, f'Matriz X estandarizada: n imágenes × {len(names)} características\n'
                   'StandardScaler: z = (x − media) / desviación, ajustado en train', 10.5, MUTED,
                   ha='center')
        self._arrow((10.2, 8.0), (9.7, 8.0))

    def _pca(self):
        self._box(.4, 6.0, 9.3, 4.0, '4 · Análisis de componentes principales (PCA)')
        cumulative = self.explorer.cumulative * 100
        ax = self._axes(1.2, 6.8, 3.3, 1.95)
        ax.plot(range(1, len(cumulative) + 1), cumulative, color='#2a78d6', lw=2)
        for level in (80, 90, 95):
            k = int(np.searchsorted(cumulative, level) + 1)
            ax.plot(k, cumulative[k - 1], 'o', color=INK, ms=6)
            ax.annotate(f'{level} %: {k}', (k, cumulative[k - 1]), (k + 7, {80: 62, 90: 75, 95: 88}[level]), fontsize=9.5)
        ax.set_ylim(0, 105)
        self._clean(ax, 'componentes', 'varianza acumulada (%)')
        scatter = pd.read_csv(self.results / 'pca_scatter.csv').query('fruit == @self.fruit')
        ax = self._axes(5.6, 6.8, 3.7, 1.95)
        for label, color, marker in ((0, FRESH, 'o'), (1, ROTTEN, '^')):
            group = scatter[scatter.label == label]
            ax.scatter(group.PC1, group.PC2, s=16, c=color, marker=marker, alpha=.7,
                       label=LABELS[label], lw=0)
        ax.legend(fontsize=9, frameon=False, loc='best')
        self._clean(ax, 'PC1', 'PC2')
        self._text(5.0, 9.6, 'T = Z·W   reduce cada vector de '
                   f'{self.vector.shape[1]} a k valores no correlacionados', 11, ha='center')
        self._arrow((2.9, 10.0), (2.9, 10.5), 'k componentes')
        self._arrow((8.2, 10.0), (8.2, 10.5), 'solo frutas frescas')

    def _models(self):
        self._box(.4, 10.5, 5.3, 4.2, '5A · Clasificación supervisada', '#eef4fc')
        self._text(.75, 11.45, 'KNN: voto ponderado de k vecinos (3, 5, 9)\n'
                   'SVM: frontera de kernel RBF (C = 1, 10)')
        validation = pd.read_csv(self.results / 'validation_metrics.csv')
        validation = validation[(validation.fruit == self.fruit) & (validation['mode'] == self.mode)]
        ax = self._axes(2.3, 12.0, 2.9, 1.3)
        labels, scores = [], []
        for method in ('KNN', 'SVM'):
            rows = validation[validation.method == method]
            for text, group in (('sin PCA', rows[rows.pca == 'none']),
                                ('con PCA', rows[rows.pca != 'none'])):
                labels.append(f'{method} {text}')
                scores.append(100 * group.f1.max())
        ax.barh(labels, scores, height=.6, color=['#9db3ac', '#2a78d6'] * 2)
        ax.bar_label(ax.containers[0], fmt='%.1f', fontsize=9.5, padding=3)
        ax.invert_yaxis()
        ax.set(xlim=(0, 118), xticks=[])
        self._clean(ax, 'mejor F1 de validación (%)')
        self._text(3.05, 14.15, 'Entrada: Z (75) o T (k)  ·  Salida: 0 fresca, 1 deteriorada\n'
                   'Ajuste en train, comparación en validación', 10.5, MUTED, ha='center')
        self._box(6.0, 10.5, 6.0, 4.2, '5B · Detección de anomalías', '#fdf3ea')
        model = self.analyzer.artifact(self.fruit, 'anomaly')
        X = np.vstack([self.analyzer.features(self.images[i], model['mode'], 128)[1]
                       for i in self.samples.index[self.samples.fruit == self.fruit]])
        errors = model['model'].score_samples(X)
        order = np.argsort(errors)
        ax = self._axes(6.95, 11.3, 4.7, 1.75)
        ax.bar(range(len(X)), errors[order], width=.8,
               color=[(FRESH, ROTTEN)[label] for label in self.matrix_labels[order]])
        ax.axhline(model['model'].threshold_, color=INK, ls='--', lw=1.5)
        ax.text(0, model['model'].threshold_ * 1.15, 'umbral', fontsize=10, color=INK)
        ax.set(yscale='log', xticks=[])
        self._clean(ax, 'muestras de test (verde: fresca, naranjo: deteriorada)', 'error E(x)')
        self._text(9.0, 14.05, 'E(x) = media de (z − ẑ)², con ẑ = reconstrucción PCA\n'
                   'E(x) sobre el umbral de validación → deteriorada', 10.5, ha='center')

    def _output(self):
        self._arrow((12.0, 12.6), (12.5, 12.6))
        # La rama 5A rodea por debajo a 5B para llegar a la selección.
        self.canvas.plot([3.0, 3.0, 12.25, 12.25], [14.7, 14.95, 14.95, 13.6], color=INK, lw=2.4,
                         solid_joinstyle='miter')
        self._arrow((12.25, 13.6), (12.5, 13.6))
        self._box(12.5, 10.5, 7.1, 4.2, '6 · Selección, evaluación y salida')
        selected = self.test[self.test.role == 'selected'].set_index('fruit')
        rows = [[FRUITS[f], METHODS[r.method], 'No' if r.pca == 'none' else str(r.components),
                 f'{100 * r.f1:.1f} %'] for f, r in selected.iterrows()]
        self._text(12.85, 11.2, 'Mayor F1 en validación; test se usa una sola vez', 11)
        for i, row in enumerate([['Fruta', 'Modelo', 'k PCA', 'F1 test'], *rows]):
            for x, cell in zip((12.85, 13.75, 15.2, 16.05), row):
                self._text(x, 11.75 + i * .42, cell, 10.5, INK if i else MUTED,
                           weight='normal' if i else 'bold')
        result = self.analyzer.analyze(self.example, self.fruit)
        self._image(17.35, 11.35, 1.9, spot_overlay(result.processed),
                    f'Salida: {LABELS[result.prediction].lower()}\n+ regiones candidatas')
        self._text(12.85, 13.95, 'Modelos .joblib y tablas .csv\nLa app Streamlit los reutiliza '
                   'sin reentrenar', 10.5, MUTED)


def draw_pipeline(results, models, target):
    """Dibuja el pipeline; lo marca si los resultados son preliminares."""
    info = json.loads((Path(results) / 'run_info.json').read_text(encoding='utf-8'))
    note = 'VISTA PREVIA: datos de prueba, no son los resultados finales' if info['preliminar'] else ''
    PipelineDiagram(results, models).draw(target, note)
