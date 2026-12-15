from pathlib import Path
import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split


class DatasetLoader:
    CLASSES = {f'{state}{fruit}': (fruit, int(state == 'rotten'))
               for fruit in ('apples', 'banana', 'oranges')
               for state in ('fresh', 'rotten')}
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    def __init__(self, root, seed=42):
        self.root = Path(root).resolve()
        self.seed = seed

    def load(self):
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)
        rows = []
        for path in sorted(self.root.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in self.EXTENSIONS:
                continue
            parts = path.relative_to(self.root).parts[:-1]
            folders = [p.lower() for p in parts]
            labels = [p for p in folders if p in self.CLASSES]
            splits = [p for p in folders if p in ('train', 'test')]
            if len(labels) != 1 or len(splits) != 1:
                continue
            fruit, label = self.CLASSES[labels[0]]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append((path.relative_to(self.root).as_posix(), fruit, label,
                         splits[0], digest))
        df = pd.DataFrame(rows, columns=['path', 'fruit', 'label', 'split', 'sha256'])
        if df.empty:
            raise ValueError('No se encontraron imágenes en train/test con las seis clases esperadas.')
        # Se excluyen imágenes idénticas con etiquetas contradictorias.
        conflicts = df.groupby('sha256')[['fruit', 'label']].nunique().max(axis=1)
        df = df[~df.sha256.isin(conflicts[conflicts > 1].index)].copy()
        # Si una imagen idéntica aparece en train y test, conservar solo test.
        df['priority'] = df.split.map({'test': 0, 'train': 1})
        df = df.sort_values(['priority', 'path']).drop_duplicates('sha256')
        return df.drop(columns='priority').reset_index(drop=True)

    def split_validation(self, df):
        # Se realiza después de excluir las imágenes ilegibles.
        df = df.copy()
        for fruit in sorted({value[0] for value in self.CLASSES.values()}):
            train = df[(df.fruit == fruit) & (df.split == 'train')]
            test = df[(df.fruit == fruit) & (df.split == 'test')]
            if (train.label.value_counts().reindex([0, 1], fill_value=0) < 5).any():
                raise ValueError(f'{fruit}: se requieren al menos 5 imágenes train por clase.')
            if test.label.nunique() != 2:
                raise ValueError(f'{fruit}: se requieren ambas clases en test.')
            _, val = train_test_split(train.index, test_size=0.2,
                                      random_state=self.seed, stratify=train.label)
            df.loc[val, 'split'] = 'validation'
        return df
