import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def supervised_model(method, variance=None, k=5, c=10):
    classifier = (KNeighborsClassifier(n_neighbors=k, weights='distance') if method == 'KNN'
                  else SVC(C=c, kernel='rbf', class_weight='balanced'))
    steps = [('scaler', StandardScaler())]
    if variance is not None:
        steps.append(('pca', PCA(n_components=variance, svd_solver='full')))
    steps.append(('classifier', classifier))
    return Pipeline(steps)


class PCAAnomalyDetector(ClassifierMixin, BaseEstimator):
    def __init__(self, variance=0.90, quantile=0.95):
        self.variance = variance
        self.quantile = quantile

    def fit(self, X, y):
        fresh = X[np.asarray(y) == 0]
        self.scaler_ = StandardScaler().fit(fresh)
        self.pca_ = PCA(n_components=self.variance, svd_solver='full').fit(self.scaler_.transform(fresh))
        self.classes_ = np.array([0, 1])
        self.threshold_ = float(np.quantile(self.score_samples(fresh), self.quantile))
        return self

    def score_samples(self, X):
        scaled = self.scaler_.transform(X)
        reconstructed = self.pca_.inverse_transform(self.pca_.transform(scaled))
        return np.mean((scaled - reconstructed)**2, axis=1)

    def calibrate(self, X, y):
        fresh = X[np.asarray(y) == 0]
        self.threshold_ = float(np.quantile(self.score_samples(fresh), self.quantile))
        return self

    def predict(self, X):
        return (self.score_samples(X) > self.threshold_).astype(int)
