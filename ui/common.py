"""Carga de resultados con caché y elementos visuales compartidos por las páginas."""
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FRUITS, LABELS, METHODS, MODES, ROLES
from src.diagrams import FRESH, ROTTEN
from src.image_preprocessor import ImagePreprocessor
from src.predictor import FruitAnalyzer

ROOT = Path(__file__).resolve().parent.parent
RESULTS, MODELS = ROOT / 'results', ROOT / 'models'
BLUE, GRAY = '#2a78d6', '#9db3ac'
LABEL_STYLE = {0: (FRESH, 'circle'), 1: (ROTTEN, 'triangle-up')}
METRICS = {'accuracy': 'Exactitud', 'precision': 'Precisión', 'recall': 'Sensibilidad', 'f1': 'F1'}
COLUMNS = {
    'fruit': 'Fruta', 'role': 'Configuración', 'method': 'Algoritmo', 'mode': 'Preprocesamiento',
    'pca': 'Varianza PCA', 'parameter': 'Parámetro', 'components': 'Dimensiones',
    'fit_seconds': 'Ajuste (s)', 'predict_ms': 'Predicción (ms/imagen)',
    'balanced_accuracy': 'Exactitud balanceada', 'validation_f1': 'F1 validación',
    'f1_low': 'F1 IC 95 % inf.', 'f1_high': 'F1 IC 95 % sup.',
    'f1_original_photos': 'F1 sin copias aumentadas',
    'tn': 'VN', 'fp': 'FP', 'fn': 'FN', 'tp': 'VP', **METRICS}
PERCENT = [*METRICS, 'balanced_accuracy', 'validation_f1', 'f1_low', 'f1_high', 'f1_original_photos']


# ---------- Datos ----------
@st.cache_data
def _read_csv(path, modified):
    return pd.read_csv(path, encoding='utf-8', keep_default_na=True)


def table(name, required=True):
    """Tabla de resultados; si falta y es obligatoria detiene la página con instrucciones."""
    path = RESULTS / f'{name}.csv'
    if path.exists():
        return _read_csv(path, path.stat().st_mtime_ns)
    if required:
        st.warning('Aún no hay resultados. Ejecuta `python main.py` en el servidor UCN y copia '
                   'las carpetas `results` y `models` a este proyecto.')
        st.stop()
    return None


def run_info():
    path = RESULTS / 'run_info.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


@st.cache_resource
def _analyzer(version):
    return FruitAnalyzer(MODELS)


def analyzer():
    """Analizador único; se recarga si cambian los modelos."""
    files = list(MODELS.glob('*.joblib'))
    if not files:
        st.warning('Aún no hay modelos entrenados. Ejecuta `python main.py` en el servidor UCN.')
        st.stop()
    return _analyzer(max(f.stat().st_mtime_ns for f in files))


def preliminary_notice():
    info = run_info()
    if info and info.get('preliminar'):
        st.warning('**Resultados preliminares.** Provienen de un conjunto de prueba, no del dataset '
                   'de Kaggle procesado en el servidor UCN. Se reemplazan al ejecutar `python main.py`.')


# ---------- Controles ----------
def fruit_selector(key, horizontal=True):
    return st.radio('Tipo de fruta', list(FRUITS), format_func=FRUITS.get, horizontal=horizontal, key=key)


def image_input(fruit, key):
    """Imagen BGR subida por el usuario o elegida entre las muestras de test."""
    source = st.radio('Origen de la imagen', ['Muestra del conjunto de prueba', 'Subir fotografía'],
                      horizontal=True, key=f'{key}_source')
    if source == 'Subir fotografía':
        upload = st.file_uploader('Imagen JPG o PNG', type=['jpg', 'jpeg', 'png'], key=f'{key}_upload')
        if upload is None:
            st.info('Sube una foto con una sola fruta y, de preferencia, fondo claro.')
            return None
        image = ImagePreprocessor.decode(upload.getvalue())
        if image is None:
            st.error('No se pudo leer la imagen. Prueba con otro archivo JPG o PNG.')
        return image
    samples = table('samples')
    samples = samples[samples.fruit == fruit].reset_index(drop=True)
    names = [f'{i + 1} · etiqueta: {LABELS[r.actual].lower()}'
             + (' · caso difícil' if r.kind == 'error' else '') for i, r in samples.iterrows()]
    choice = st.selectbox('Muestra', range(len(samples)), format_func=names.__getitem__,
                          key=f'{key}_{fruit}_sample')
    return None if choice is None else sample_image(samples.file[choice])


def sample_image(filename):
    return ImagePreprocessor.read(RESULTS / 'samples' / filename)


# ---------- Presentación ----------
def rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def percent(value, digits=1):
    return f'{100 * value:.{digits}f} %'.replace('.', ',')


def number(value, digits=2):
    return f'{value:.{digits}f}'.replace('.', ',')


def pca_label(value):
    return 'Sin PCA' if str(value) == 'none' else f'{float(value):.0%}'


def show_table(df):
    """Muestra métricas con nombres en español y formato uniforme."""
    shown = df.copy()
    for column, labels in [('fruit', FRUITS), ('role', ROLES), ('method', METHODS), ('mode', MODES)]:
        if column in shown:
            shown[column] = shown[column].map(labels)
    if 'pca' in shown:
        shown['pca'] = shown['pca'].map(pca_label)
    formats = {COLUMNS[c]: st.column_config.NumberColumn(format='%.1f %%')
               for c in PERCENT if c in shown}
    for column in (c for c in PERCENT if c in shown):
        shown[column] = shown[column] * 100
    for column in (c for c in ('fit_seconds', 'predict_ms') if c in shown):
        formats[COLUMNS[column]] = st.column_config.NumberColumn(format='%.4f')
    st.dataframe(shown.rename(columns=COLUMNS), hide_index=True, use_container_width=True,
                 column_config=formats)


def show_chart(fig, x='', y='', height=360, **layout):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), xaxis_title=x, yaxis_title=y,
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0),
                      hoverlabel=dict(font_size=13), **layout)
    st.plotly_chart(fig, use_container_width=True)


def bars(df, x, series, height=360, y_title='%', text=True):
    """Barras agrupadas en porcentaje. series: lista de (columna, nombre, color)."""
    fig = go.Figure([go.Bar(
        x=df[x], y=100 * df[column], name=name, marker_color=color,
        text=[f'{100 * v:.1f}' for v in df[column]] if text else None, textposition='outside',
        hovertemplate='%{x}<br>' + name + ': %{y:.1f} %<extra></extra>')
        for column, name, color in series])
    fig.update_yaxes(range=[0, 112], tickvals=list(range(0, 101, 20)))
    show_chart(fig, y=y_title, height=height, barmode='group', bargap=.25, bargroupgap=.06)


def class_scatter(df, x, y, height=430):
    """Dispersión por clase, con color y símbolo distintos."""
    return go.Figure([go.Scatter(
        x=group[x], y=group[y], mode='markers', name=LABELS[label],
        marker=dict(color=LABEL_STYLE[label][0], symbol=LABEL_STYLE[label][1], size=8, opacity=.65),
        hovertemplate=f'{x}: %{{x:.2f}}<br>{y}: %{{y:.2f}}<extra>{LABELS[label]}</extra>')
        for label, group in df.groupby('label')])


def confusion_chart(row):
    matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    names = list(LABELS.values())
    fig = go.Figure(go.Heatmap(
        z=share, x=names, y=names, colorscale=[[0, '#eef4fc'], [1, '#1d5ba8']], zmin=0, zmax=1,
        showscale=False, text=[[f'{n}<br>({s:.0%})' for n, s in zip(*r)] for r in zip(matrix, share)],
        texttemplate='%{text}', textfont_size=16, hoverinfo='skip', xgap=3, ygap=3))
    fig.update_yaxes(autorange='reversed')
    show_chart(fig, 'Predicción', 'Etiqueta real', height=320)
