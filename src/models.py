import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def supervised_model(method, parameter, n_components=None):
    """Pipeline escalado -> PCA opcional -> clasificador.

    parameter es k en KNN y C en SVM. n_components admite una fracción de
    varianza (0-1) o un número entero de componentes.
    """
    if method == 'KNN':
        classifier = KNeighborsClassifier(n_neighbors=parameter, weights='distance')
    elif method == 'SVM':
        classifier = SVC(C=parameter, kernel='rbf', class_weight='balanced')
    else:
        raise ValueError(f'Método desconocido: {method}')
    steps = [('scaler', StandardScaler())]
    if n_components is not None:
        steps.append(('pca', PCA(n_components=n_components, svd_solver='full')))
    return Pipeline([*steps, ('classifier', classifier)])


class PCAAnomalyDetector(ClassifierMixin, BaseEstimator):
    """Aprende solo frutas frescas; lo que PCA no logra reconstruir es anómalo."""

    # Una característica casi constante en frescas (p. ej. un tono que nunca
    # aparece) produciría valores z enormes que dominarían el error.
    Z_LIMIT = 8

    def __init__(self, variance=0.90, quantile=0.95):
        self.variance = variance
        self.quantile = quantile

    def fit(self, X, y):
        fresh = X[np.asarray(y) == 0]
        self.scaler_ = StandardScaler().fit(fresh)
        self.pca_ = PCA(n_components=self.variance, svd_solver='full').fit(self._scale(fresh))
        self.classes_ = np.array([0, 1])
        return self.calibrate(X, y)

    def calibrate(self, X, y):
        """Fija el umbral como cuantil del error de muestras frescas."""
        fresh = X[np.asarray(y) == 0]
        self.threshold_ = float(np.quantile(self.score_samples(fresh), self.quantile))
        return self

    def _scale(self, X):
        return np.clip(self.scaler_.transform(X), -self.Z_LIMIT, self.Z_LIMIT)

    def feature_errors(self, X):
        """Error cuadrático de reconstrucción de cada característica."""
        scaled = self._scale(X)
        return (scaled - self.pca_.inverse_transform(self.pca_.transform(scaled))) ** 2

    def score_samples(self, X):
        return self.feature_errors(X).mean(axis=1)

    def predict(self, X):
        return (self.score_samples(X) > self.threshold_).astype(int)


class PCAExplorer:
    """PCA completo ajustado en train, para visualizar e interpretar componentes."""

    def fit(self, X, names):
        self.names = list(names)
        self.scaler = StandardScaler().fit(X)
        self.pca = PCA(svd_solver='full').fit(self.scaler.transform(X))
        return self

    @property
    def cumulative(self):
        return np.cumsum(self.pca.explained_variance_ratio_)

    def project(self, X):
        return self.pca.transform(self.scaler.transform(X))

    def reconstruct(self, X, k):
        """Reconstruye las características usando solo los k primeros componentes."""
        scores = self.project(X)
        scores[:, k:] = 0
        return self.scaler.inverse_transform(self.pca.inverse_transform(scores))
