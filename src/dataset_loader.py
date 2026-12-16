from pathlib import Path
import hashlib
import re

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


class DatasetLoader:
    """Cataloga el dataset y construye particiones sin fuga de información."""

    CLASSES = {f'{state}{fruit}': (fruit, int(state == 'rotten'))
               for fruit in ('apples', 'banana', 'oranges')
               for state in ('fresh', 'rotten')}
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    # El dataset incluye copias aumentadas que se reconocen por el prefijo del archivo.
    AUGMENTATION = re.compile(r'^(rotated_by_\d+_|saltandpepper_|translation_|vertical_flip_)+', re.I)
    MIN_GROUPS = 5

    def __init__(self, root, seed=42):
        self.root = Path(root).resolve()
        self.seed = seed

    @classmethod
    def base_name(cls, filename):
        """Nombre de la fotografía original de la que proviene un archivo."""
        return cls.AUGMENTATION.sub('', Path(filename).stem).strip().lower()

    def load(self):
        if not self.root.is_dir():
            raise FileNotFoundError(f'No existe la carpeta de datos: {self.root}')
        rows = []
        for path in sorted(self.root.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in self.EXTENSIONS:
                continue
            folders = [p.lower() for p in path.relative_to(self.root).parts[:-1]]
            labels = [p for p in folders if p in self.CLASSES]
            splits = [p for p in folders if p in ('train', 'test')]
            if len(labels) != 1 or len(splits) != 1:
                continue
            fruit, label = self.CLASSES[labels[0]]
            base = self.base_name(path.name)
            rows.append({
                'path': path.relative_to(self.root).as_posix(), 'fruit': fruit, 'label': label,
                'original_split': splits[0], 'group': f'{labels[0]}/{base}',
                'augmented': base != path.stem.strip().lower(),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        df = pd.DataFrame(rows)
        if df.empty:
            raise ValueError('No se encontraron imágenes en train/test con las seis clases esperadas.')
        return self._remove_duplicates(df)

    @staticmethod
    def _remove_duplicates(df):
        # Se excluyen imágenes idénticas con etiquetas contradictorias.
        conflicts = df.groupby('sha256')[['fruit', 'label']].nunique().max(axis=1)
        df = df[~df.sha256.isin(conflicts[conflicts > 1].index)]
        # 'test' < 'train': ante copias idénticas se conserva la de test.
        return (df.sort_values(['original_split', 'path']).drop_duplicates('sha256')
                .reset_index(drop=True))

    def partition(self, df):
        """Asigna train/validation/test (60/20/20) por fotografía original.

        Todas las variantes de una fotografía quedan en la misma partición, de
        modo que el modelo nunca se evalúa con una copia de lo que ya vio.
        """
        df = df.assign(split='train')
        for fruit, subset in df.groupby('fruit'):
            groups = subset.groupby('label').group.nunique().reindex([0, 1], fill_value=0)
            if (groups < self.MIN_GROUPS).any():
                raise ValueError(f'{fruit}: se requieren al menos {self.MIN_GROUPS} '
                                 'fotografías originales por clase.')
            test = self._fold(subset, 5)
            rest = subset.drop(test)
            df.loc[test, 'split'] = 'test'
            df.loc[self._fold(rest, 4), 'split'] = 'validation'
        return df

    def _fold(self, subset, n_splits):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        _, held_out = next(splitter.split(subset, subset.label, subset.group))
        return subset.index[held_out]

    @staticmethod
    def leakage_report(df):
        """Proporción de imágenes de test con una variante en train, según partición."""
        rows = []
        for fruit, subset in df.groupby('fruit'):
            for name, column in [('original', 'original_split'), ('grouped', 'split')]:
                train = set(subset.loc[subset[column] == 'train', 'group'])
                test = subset[subset[column] == 'test']
                rows.append({'fruit': fruit, 'partition': name, 'test_images': len(test),
                             'leaked_fraction': test.group.isin(train).mean()})
        return pd.DataFrame(rows)
