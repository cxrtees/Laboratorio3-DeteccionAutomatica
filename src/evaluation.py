import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)


def metrics(y, predicted):
    """Métricas con 'deteriorada' (1) como clase positiva."""
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {'accuracy': accuracy_score(y, predicted),
            'balanced_accuracy': balanced_accuracy_score(y, predicted),
            'precision': precision_score(y, predicted, zero_division=0),
            'recall': recall_score(y, predicted, zero_division=0),
            'f1': f1_score(y, predicted, zero_division=0),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def bootstrap_f1(y, predicted, groups, repetitions=1000, seed=42):
    """Intervalo de 95 % del F1 remuestreando fotografías originales, no copias."""
    y, predicted = np.asarray(y), np.asarray(predicted)
    _, codes = np.unique(groups, return_inverse=True)
    # Conteos TP/FP/FN por grupo: cada remuestreo se reduce a una suma.
    counts = np.stack([np.bincount(codes, weights=w) for w in (
        (y == 1) & (predicted == 1), (y == 0) & (predicted == 1), (y == 1) & (predicted == 0))])
    n = counts.shape[1]
    draws = np.random.default_rng(seed).integers(0, n, size=(repetitions, n))
    tp, fp, fn = counts[:, draws].sum(axis=2)
    scores = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    low, high = np.quantile(scores, [0.025, 0.975])
    return {'f1_low': float(low), 'f1_high': float(high)}
