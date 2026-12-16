"""Evalúa fotografías propias con los modelos ya entrenados.

Carpetas esperadas: data/propias/{freshapples,rottenapples,freshbanana,rottenbanana,
freshoranges,rottenoranges}. Basta con las que tengan fotografías.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.dataset_loader import DatasetLoader
from src.image_preprocessor import ImagePreprocessor
from src.predictor import FruitAnalyzer


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--input', default='data/propias')
    parser.add_argument('--models', default='models')
    parser.add_argument('--output', default='results/own_photos.csv')
    args = parser.parse_args()
    analyzer, rows = FruitAnalyzer(args.models), []
    for folder, (fruit, label) in DatasetLoader.CLASSES.items():
        for path in sorted((Path(args.input) / folder).glob('*')):
            if path.suffix.lower() not in DatasetLoader.EXTENSIONS:
                continue
            image = ImagePreprocessor.read(path)
            if image is None:
                print('Ilegible, se omite:', path)
                continue
            result = analyzer.analyze(image, fruit)
            rows.append({'file': path.name, 'fruit': fruit, 'actual': label,
                         'predicted': result.prediction, 'score': round(result.score, 4),
                         'fallback': result.processed['fallback']})
    if not rows:
        raise SystemExit(f'No se encontraron fotografías en {args.input}.')
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(df.to_string(index=False))
    print(f'Aciertos: {(df.actual == df.predicted).sum()} de {len(df)}')


if __name__ == '__main__':
    main()
