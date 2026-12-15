import argparse
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.dataset_loader import DatasetLoader
from src.image_preprocessor import ImagePreprocessor
from src.feature_extractor import FeatureExtractor
from src.models import supervised_model, PCAAnomalyDetector
from src.evaluation import metrics


def main():
    parser = argparse.ArgumentParser(description='Experimentación reproducible FruitInspect')
    parser.add_argument('--input', default='data/raw')
    parser.add_argument('--output', default='results')
    parser.add_argument('--models', default='models')
    parser.add_argument('--size', type=int, default=128)
    args = parser.parse_args()
    if args.size < 32:
        parser.error('--size debe ser >= 32')
    output, model_dir = Path(args.output), Path(args.models)
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    loader = DatasetLoader(args.input)
    preprocessor, extractor = ImagePreprocessor(args.size), FeatureExtractor()
    catalog = loader.load()
    features = {'segmented': [], 'whole': []}
    valid, rejected, fallback = [], [], []
    for i, row in enumerate(catalog.itertuples(index=False)):
        image = preprocessor.read(loader.root / row.path)
        if image is None:
            rejected.append(row.path)
            continue
        segmented = preprocessor.process(image, True)
        whole = preprocessor.process(image, False)
        features['segmented'].append(extractor.extract(segmented))
        features['whole'].append(extractor.extract(whole))
        valid.append(i)
        fallback.append(segmented['fallback'])
        if (i+1) % 500 == 0:
            print(f'Procesadas {i+1}/{len(catalog)} imágenes', flush=True)
    if not valid:
        raise ValueError('No se pudo leer ninguna imagen.')
    df = loader.split_validation(catalog.iloc[valid].reset_index(drop=True))
    df['mask_fallback'] = fallback
    df.to_csv(output / 'catalog.csv', index=False)
    pd.DataFrame({'path': rejected}).to_csv(output / 'rejected.csv', index=False)
    arrays = {key: np.vstack(value) for key, value in features.items()}
    for mode, matrix in arrays.items():
        pd.concat([df[['path', 'fruit', 'label', 'split']],
                   pd.DataFrame(matrix, columns=extractor.names())], axis=1).to_csv(
                       output / f'features_{mode}.csv', index=False)
    df.groupby(['fruit', 'split', 'label']).size().rename('count').reset_index().to_csv(
        output / 'distribution.csv', index=False)
    print(f'Imágenes válidas: {len(df)}; ilegibles: {len(rejected)}', flush=True)
    validation_rows, test_rows, scatter_rows, variance_rows, prediction_rows = [], [], [], [], []
    for fruit in sorted(df.fruit.unique()):
        print(f'Experimentando: {fruit}', flush=True)
        ix = {split: np.flatnonzero((df.fruit == fruit) & (df.split == split))
              for split in ('train', 'validation', 'test')}
        y = {split: df.label.to_numpy()[indices] for split, indices in ix.items()}
        candidates, anomalies = [], []
        for mode, matrix in arrays.items():
            X = {split: matrix[indices] for split, indices in ix.items()}
            for method, params in [('KNN', [3, 5, 9]), ('SVM', [1, 10])]:
                for param in params:
                    if method == 'KNN' and param > len(y['train']):
                        continue
                    for variance in (None, 0.80, 0.90, 0.95):
                        model = supervised_model(method, variance, k=param, c=param)
                        start = perf_counter()
                        model.fit(X['train'], y['train'])
                        fit_time = perf_counter() - start
                        start = perf_counter()
                        pred = model.predict(X['validation'])
                        predict_time = perf_counter() - start
                        n = (model.named_steps['pca'].n_components_ if variance is not None
                             else matrix.shape[1])
                        row = {'fruit': fruit, 'mode': mode, 'method': method,
                               'pca': 'none' if variance is None else str(variance),
                               'parameter': param, 'components': n,
                               'fit_seconds': fit_time, 'predict_seconds': predict_time,
                               **metrics(y['validation'], pred)}
                        validation_rows.append(row)
                        candidates.append((row, model))
            for variance in (0.80, 0.90, 0.95):
                for quantile in (0.90, 0.95, 0.99):
                    model = PCAAnomalyDetector(variance, quantile)
                    start = perf_counter()
                    model.fit(X['train'], y['train']).calibrate(X['validation'], y['validation'])
                    fit_time = perf_counter() - start
                    start = perf_counter()
                    pred = model.predict(X['validation'])
                    predict_time = perf_counter() - start
                    row = {'fruit': fruit, 'mode': mode, 'method': 'Anomaly',
                           'pca': str(variance), 'parameter': quantile,
                           'components': model.pca_.n_components_, 'fit_seconds': fit_time,
                           'predict_seconds': predict_time, **metrics(y['validation'], pred)}
                    validation_rows.append(row)
                    anomalies.append((row, model))
        # Selección exclusivamente por validación, con desempate reproducible.
        rank = lambda item: (item[0]['f1'], item[0]['balanced_accuracy'], -item[0]['components'])
        best_sup = max(candidates, key=rank)
        best_anom = max(anomalies, key=rank)
        best_base = max((item for item in candidates if item[0]['pca'] == 'none'), key=rank)
        best_pca = max((item for item in candidates if item[0]['pca'] != 'none'), key=rank)
        best = max((best_sup, best_anom), key=rank)
        for role, item in [('baseline', best_base), ('supervised_pca', best_pca),
                           ('anomaly', best_anom), ('selected', best)]:
            row, model = item
            Xtest = arrays[row['mode']][ix['test']]
            start = perf_counter()
            pred = model.predict(Xtest)
            elapsed = perf_counter() - start
            test_rows.append({**row, 'role': role, 'validation_f1': row['f1'],
                              'predict_seconds': elapsed, **metrics(y['test'], pred)})
            for index, prediction in zip(ix['test'], pred):
                prediction_rows.append({'fruit': fruit, 'role': role,
                                        'path': df.loc[index, 'path'],
                                        'actual': int(df.loc[index, 'label']), 'predicted': int(prediction)})
        # Guardar dos enfoques y el ganador sin volver a ajustarlos con test.
        for role, item in [('supervised', best_sup), ('supervised_pca', best_pca), ('anomaly', best_anom), ('selected', best)]:
            row, model = item
            joblib.dump({'model': model, 'mode': row['mode'], 'method': row['method'],
                         'variance': row['pca'], 'components': row['components'],
                         'validation_f1': row['f1'], 'size': args.size}, model_dir / f'{fruit}_{role}.joblib')
        # PCA exploratorio para visualizar la varianza y las clases; ajustado solo en train.
        mode = best[0]['mode']
        matrix = arrays[mode]
        scaler = StandardScaler().fit(matrix[ix['train']])
        pca = PCA(svd_solver='full').fit(scaler.transform(matrix[ix['train']]))
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        for i, value in enumerate(cumulative, start=1):
            variance_rows.append({'fruit': fruit, 'component': i, 'cumulative': value})
        coords = pca.transform(scaler.transform(matrix[ix['test']]))
        for index, point in zip(ix['test'], coords):
            scatter_rows.append({'fruit': fruit, 'pc1': point[0], 'pc2': point[1],
                                 'label': df.loc[index, 'label']})
    for name, rows in [('validation_metrics', validation_rows), ('test_metrics', test_rows),
                       ('pca_variance', variance_rows), ('pca_scatter', scatter_rows),
                       ('predictions', prediction_rows)]:
        pd.DataFrame(rows).to_csv(output / f'{name}.csv', index=False)
    selected = pd.DataFrame(test_rows).query("role == 'selected'")
    print(selected[['fruit', 'method', 'mode', 'pca', 'accuracy', 'f1']].to_string(index=False))
    print('Resultados guardados en', output, '| Modelos en', model_dir)


if __name__ == '__main__':
    main()
