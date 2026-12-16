"""Experimentación completa: características, búsqueda, evaluación y exportación."""
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import json
import os
import platform

import cv2
import joblib
import numpy as np
import pandas as pd

from src.dataset_loader import DatasetLoader
from src.evaluation import bootstrap_f1, metrics
from src.feature_extractor import FeatureExtractor
from src.image_preprocessor import ImagePreprocessor
from src.models import PCAAnomalyDetector, PCAExplorer, supervised_model


def extract_modes(path, size, modes):
    """Características de una imagen en cada preprocesamiento (None si es ilegible)."""
    cv2.setNumThreads(1)
    preprocessor, extractor = ImagePreprocessor(size), FeatureExtractor()
    image = preprocessor.read(path)
    if image is None:
        return None
    processed = [preprocessor.process(image, mode) for mode in modes]
    return np.stack([extractor.extract(p) for p in processed]), [p['fallback'] for p in processed]


class ExperimentRunner:
    SPLITS = ('train', 'validation', 'test')

    def __init__(self, config, data_dir, output_dir, model_dir, jobs=-1, preliminary=False):
        self.config = config
        self.loader = DatasetLoader(data_dir, config.seed)
        self.output, self.model_dir = Path(output_dir), Path(model_dir)
        self.jobs = jobs
        self.preliminary = preliminary
        self.tables = {}

    # ---------- Orquestación ----------
    def run(self):
        started, start = datetime.now().astimezone(), perf_counter()
        self.output.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._prepare()
        extraction = perf_counter() - start
        for fruit in sorted(self.catalog.fruit.unique()):
            print(f'Experimentando: {fruit}', flush=True)
            self._run_fruit(fruit)
        self._export_samples()
        for name, rows in self.tables.items():
            pd.DataFrame(rows).to_csv(self.output / f'{name}.csv', index=False)
        self._save_run_info(started, extraction, perf_counter() - start)
        return pd.DataFrame(self.tables['test_metrics'])

    def _add(self, table, rows):
        self.tables.setdefault(table, []).extend(rows)

    # ---------- Datos y características ----------
    def _prepare(self):
        catalog, modes = self.loader.load(), self.config.modes
        print(f'Extrayendo características de {len(catalog)} imágenes '
              f'({joblib.effective_n_jobs(self.jobs)} procesos)', flush=True)
        results = joblib.Parallel(n_jobs=self.jobs, batch_size=32, verbose=1)(
            joblib.delayed(extract_modes)(self.loader.root / path, self.config.size, modes)
            for path in catalog.path)
        readable = np.array([r is not None for r in results])
        catalog[~readable][['path']].to_csv(self.output / 'rejected.csv', index=False)
        results = [r for r in results if r is not None]
        if not results:
            raise ValueError('No se pudo leer ninguna imagen.')
        # Arreglo (imágenes, preprocesamientos, características).
        cube = np.stack([features for features, _ in results])
        self.features = {mode: cube[:, i] for i, mode in enumerate(modes)}
        self.catalog = self.loader.partition(catalog[readable].reset_index(drop=True))
        self.catalog.to_csv(self.output / 'catalog.csv', index=False)
        (self.catalog.groupby(['fruit', 'split', 'label'])
         .agg(images=('path', 'size'), originals=('group', 'nunique')).reset_index()
         .to_csv(self.output / 'distribution.csv', index=False))
        self.loader.leakage_report(self.catalog).to_csv(self.output / 'leakage.csv', index=False)
        fallback = pd.DataFrame([f for _, f in results], columns=list(modes))
        (fallback.groupby(self.catalog.fruit).mean().rename_axis('fruit').reset_index()
         .melt('fruit', var_name='mode', value_name='fallback_rate')
         .to_csv(self.output / 'segmentation.csv', index=False))

    # ---------- Experimentos por fruta ----------
    def _run_fruit(self, fruit):
        rows = self.catalog[self.catalog.fruit == fruit]
        index = {s: rows.index[rows.split == s].to_numpy() for s in self.SPLITS}
        y = {s: rows.label.loc[i].to_numpy() for s, i in index.items()}
        candidates = [self._fit_candidate(fruit, spec, index, y) for spec in self._grid()]
        self._add('validation_metrics', [row for row, _ in candidates])
        chosen = self._select(candidates)
        for role, (row, model) in chosen.items():
            self._evaluate(fruit, role, row, model, index['test'], y['test'])
        best_supervised = max((chosen['baseline'], chosen['supervised_pca']), key=self._rank)[0]
        self._component_curve(fruit, chosen['supervised_pca'][0], index, y)
        self._leakage_experiment(fruit, best_supervised, rows)
        self._explore_pca(fruit, chosen['selected'][0]['mode'], index)

    def _grid(self):
        """Todas las configuraciones: (preprocesamiento, método, parámetro, varianza)."""
        for mode in self.config.modes:
            for method, parameters in self.config.supervised:
                for parameter in parameters:
                    for variance in (None, *self.config.variances):
                        yield mode, method, parameter, variance
            for quantile in self.config.quantiles:
                for variance in self.config.variances:
                    yield mode, 'Anomaly', quantile, variance

    def _fit_candidate(self, fruit, spec, index, y):
        mode, method, parameter, variance = spec
        X = self.features[mode]
        start = perf_counter()
        if method == 'Anomaly':
            model = PCAAnomalyDetector(variance, parameter).fit(X[index['train']], y['train'])
            model.calibrate(X[index['validation']], y['validation'])
            components = model.pca_.n_components_
        else:
            model = supervised_model(method, parameter, variance).fit(X[index['train']], y['train'])
            components = model['pca'].n_components_ if variance else X.shape[1]
        fit_seconds = perf_counter() - start
        predicted, milliseconds = self._timed_predict(model, X[index['validation']])
        return {'fruit': fruit, 'mode': mode, 'method': method, 'parameter': parameter,
                'pca': 'none' if variance is None else variance, 'components': int(components),
                'fit_seconds': fit_seconds, 'predict_ms': milliseconds,
                **metrics(y['validation'], predicted)}, model

    @staticmethod
    def _timed_predict(model, X):
        start = perf_counter()
        predicted = model.predict(X)
        return predicted, 1000 * (perf_counter() - start) / len(X)

    @staticmethod
    def _rank(item):
        """F1 de validación; desempata exactitud balanceada y menor dimensión."""
        row = item[0]
        return row['f1'], row['balanced_accuracy'], -row['components']

    def _select(self, candidates):
        candidates = [c for c in candidates if c[0]['mode'] not in self.config.reference_modes]

        def best(condition):
            return max(filter(lambda item: condition(item[0]), candidates), key=self._rank)
        return {'baseline': best(lambda r: r['pca'] == 'none'),
                'supervised_pca': best(lambda r: r['method'] != 'Anomaly' and r['pca'] != 'none'),
                'anomaly': best(lambda r: r['method'] == 'Anomaly'),
                'selected': best(lambda r: True)}

    def _evaluate(self, fruit, role, row, model, test, y):
        """Única evaluación en test; los modelos ya no se vuelven a ajustar."""
        predicted, milliseconds = self._timed_predict(model, self.features[row['mode']][test])
        catalog = self.catalog.loc[test]
        original = ~catalog.augmented.to_numpy()
        f1_original = metrics(y[original], predicted[original])['f1'] if original.any() else np.nan
        self._add('test_metrics', [{
            **row, 'role': role, 'validation_f1': row['f1'], **metrics(y, predicted),
            'predict_ms': milliseconds, 'f1_original_photos': f1_original,
            **bootstrap_f1(y, predicted, catalog.group, self.config.bootstrap, self.config.seed)}])
        self._add('predictions', [
            {'fruit': fruit, 'role': role, 'path': path, 'actual': int(a), 'predicted': int(p)}
            for path, a, p in zip(catalog.path, y, predicted)])
        joblib.dump({'model': model, 'size': self.config.size, 'fruit': fruit,
                     **{k: row[k] for k in ('mode', 'method', 'parameter', 'pca', 'components')}},
                    self.model_dir / f'{fruit}_{role}.joblib')

    def _component_curve(self, fruit, row, index, y):
        """Efecto de la cantidad de componentes con el resto de la configuración fija."""
        X = self.features[row['mode']]
        rows = []
        for k in (k for k in self.config.component_grid if k <= min(len(index['train']), X.shape[1])):
            model = supervised_model(row['method'], row['parameter'], k)
            model.fit(X[index['train']], y['train'])
            predicted, milliseconds = self._timed_predict(model, X[index['validation']])
            rows.append({'fruit': fruit, 'components': k, 'predict_ms': milliseconds,
                         'variance': model['pca'].explained_variance_ratio_.sum(),
                         **metrics(y['validation'], predicted)})
        self._add('component_curve', rows)

    def _leakage_experiment(self, fruit, row, catalog):
        """Misma configuración con la partición original y con la agrupada."""
        X = self.features[row['mode']]
        for name, column in [('original', 'original_split'), ('grouped', 'split')]:
            train, test = (catalog[catalog[column] == s] for s in ('train', 'test'))
            if train.label.nunique() < 2 or test.empty:
                continue
            variance = None if row['pca'] == 'none' else row['pca']
            model = supervised_model(row['method'], row['parameter'], variance)
            model.fit(X[train.index], train.label)
            self._add('leakage_experiment', [{
                'fruit': fruit, 'partition': name, 'train_images': len(train),
                'test_images': len(test), **metrics(test.label, model.predict(X[test.index]))}])

    def _explore_pca(self, fruit, mode, index):
        X, names = self.features[mode], FeatureExtractor.names()
        explorer = PCAExplorer().fit(X[index['train']], names)
        joblib.dump({'explorer': explorer, 'mode': mode}, self.model_dir / f'{fruit}_explorer.joblib')
        coordinates = explorer.project(X[index['test']])[:, :5]
        labels, paths = (self.catalog.loc[index['test'], c] for c in ('label', 'path'))
        self._add('pca_scatter', [
            {'fruit': fruit, 'path': path, 'label': label,
             **{f'PC{i + 1}': value for i, value in enumerate(point)}}
            for path, label, point in zip(paths, labels, coordinates)])

    # ---------- Exportación ----------
    def _export_samples(self):
        """Copias pequeñas de imágenes de test, para usar la app sin el dataset completo."""
        predictions = pd.DataFrame(self.tables['predictions']).query("role == 'selected'")
        correct = predictions.actual == predictions.predicted
        n = self.config.samples_per_class
        chosen = pd.concat([
            predictions[correct].groupby(['fruit', 'actual'])
            .sample(frac=1, random_state=self.config.seed)
            .groupby(['fruit', 'actual']).head(n).assign(kind='correct'),
            predictions[~correct].groupby('fruit').head(n).assign(kind='error')])
        folder = self.output / 'samples'
        folder.mkdir(exist_ok=True)
        files = []
        for i, path in enumerate(chosen.path):
            image = ImagePreprocessor.read(self.loader.root / path)
            scale = min(1, 320 / max(image.shape[:2]))
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            files.append(f'sample_{i:03}.png')
            (folder / files[-1]).write_bytes(cv2.imencode('.png', image)[1].tobytes())
        self.tables['samples'] = chosen.assign(file=files).to_dict('records')

    def _save_run_info(self, started, extraction, total):
        """Registro del equipo en que se ejecutó la experimentación."""
        info = {
            'preliminar': self.preliminary,
            'inicio': started.isoformat(timespec='seconds'), 'equipo': platform.node(),
            'sistema': platform.platform(), 'nucleos': os.cpu_count(),
            'procesos_extraccion': joblib.effective_n_jobs(self.jobs),
            'segundos_extraccion': round(extraction, 1), 'segundos_total': round(total, 1),
            'carpeta_datos': str(self.loader.root), 'imagenes': len(self.catalog),
            'fotografias_originales': int(self.catalog.group.nunique()),
            'caracteristicas': len(FeatureExtractor.names()),
            'configuraciones_por_fruta': sum(1 for _ in self._grid()), 'semilla': self.config.seed,
            'python': platform.python_version(),
            **{p: version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'scikit-image')}}
        (self.output / 'run_info.json').write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
