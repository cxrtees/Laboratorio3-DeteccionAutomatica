"""Página principal: clasifica una imagen y muestra por qué."""
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FRUITS, LABELS, METHODS, MODES, ROLES
from src.diagrams import masked_rgb, spot_overlay
from src.feature_extractor import FeatureExtractor
from src.image_preprocessor import ImagePreprocessor
from ui.common import analyzer, fruit_selector, image_input, number, percent, rgb, show_chart


def render():
    st.title('Analizar una fruta')
    st.caption('Evalúa solo el deterioro visible. No indica si la fruta es segura para el consumo.')
    service = analyzer()
    left, right = st.columns([2, 3], gap='large')
    with left:
        fruit = fruit_selector('analyze_fruit')
        role = st.selectbox('Modelo', list(ROLES), format_func=ROLES.get)
        image = image_input(fruit, 'analyze')
        if image is None:
            return
        image = _adjustments(image)
        threshold = _threshold_control(service, fruit) if role == 'anomaly' else None
    result = service.analyze(image, fruit, role, threshold)
    with right:
        _verdict(result, fruit)
        st.image(rgb(image), width=330, caption='Imagen analizada')
    tabs = st.tabs(['Procesamiento', 'Características', 'Comparar modelos', 'Comparar segmentaciones'])
    with tabs[0]:
        _stages(result)
    with tabs[1]:
        _features(result)
    with tabs[2]:
        _compare_models(service, image, fruit)
    with tabs[3]:
        _compare_modes(service, image, result.artifact['size'])


def _adjustments(image):
    """Perturbaciones para comprobar la robustez del modelo."""
    with st.expander('Simular otras condiciones de captura'):
        brightness = st.slider('Brillo', 0.4, 1.6, 1.0, 0.05)
        angle = st.slider('Rotación (grados)', -180, 180, 0, 5)
        blur = st.slider('Desenfoque', 0, 10, 0)
    if brightness != 1:
        image = cv2.convertScaleAbs(image, alpha=brightness)
    if angle:
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        image = cv2.warpAffine(image, matrix, (w, h), borderValue=(255, 255, 255))
    return cv2.GaussianBlur(image, (0, 0), blur) if blur else image


def _threshold_control(service, fruit):
    calibrated = service.artifact(fruit, 'anomaly')['model'].threshold_
    factor = st.slider('Umbral de anomalía (veces el calibrado)', 0.25, 4.0, 1.0, 0.05,
                       help='Más bajo: detecta más deterioro, pero rechaza más frutas frescas.')
    return calibrated * factor


def _verdict(result, fruit):
    if result.prediction:
        st.error(f'### ⚠️ {FRUITS[fruit]}: fruta potencialmente deteriorada')
    else:
        st.success(f'### ✔️ {FRUITS[fruit]}: fruta visualmente fresca')
    if result.processed['fallback']:
        st.warning('No se logró separar la fruta del fondo: se analizó la imagen completa. '
                   'El resultado es menos confiable; prueba con un fondo claro y liso.')
    artifact = result.artifact
    columns = st.columns(3)
    columns[0].metric('Algoritmo', METHODS[artifact['method']])
    columns[1].metric('Dimensiones usadas', artifact['components'])
    columns[2].metric('Evidencia de deterioro', number(result.score),
                      help=f'{result.score_name}. Positiva: deteriorada. Cerca de cero: caso dudoso.')


def _stages(result):
    processed = result.processed
    stages = [(rgb(processed['bgr']), f'1. Normalizada a {processed["mask"].shape[0]} píxeles'),
              (processed['mask'], '2. Máscara de la fruta'),
              (masked_rgb(processed), '3. Región analizada'),
              (spot_overlay(processed), '4. Posibles signos de deterioro')]
    for column, (image, caption) in zip(st.columns(4), stages):
        column.image(image, caption=caption, use_container_width=True)
    values = dict(zip(FeatureExtractor.names(), result.features[0]))
    for column, (key, name) in zip(st.columns(4), [
            ('dark_fraction', '🟥 Zona oscura'), ('brown_fraction', '🟧 Zona parda'),
            ('mold_fraction', '🟦 Zona clara grisácea')]):
        column.metric(name, percent(values[key]))
    st.caption('Las zonas coloreadas son reglas sobre HSV: ayudan a interpretar, pero no son una '
               'localización validada. Reflejos, tallos y sombras también pueden marcarse. '
               f'Preprocesamiento del modelo: {MODES[result.artifact["mode"]]}.')


def _features(result):
    histogram = result.features[0, :48].reshape(3, 16)
    channels = [('Tono (H)', '#2a78d6'), ('Saturación (S)', '#9a5fc9'), ('Brillo (V)', '#52645f')]
    for column, values, (name, color) in zip(st.columns(3), histogram, channels):
        with column:
            show_chart(go.Figure(go.Bar(y=100 * values, marker_color=color,
                                        hovertemplate='Intervalo %{x}: %{y:.1f} %<extra></extra>')),
                       name, '% de píxeles', height=240)
    names = FeatureExtractor.names()
    if result.is_anomaly_model:
        errors = pd.Series(result.artifact['model'].feature_errors(result.features)[0], names)
        top = errors.nlargest(10)[::-1]
        st.markdown('**Características que PCA reconstruye peor** (las más anómalas en esta fruta)')
        show_chart(go.Figure(go.Bar(x=top.values, y=top.index, orientation='h', marker_color='#2a78d6')),
                   'Error cuadrático', height=320)
    st.dataframe(pd.DataFrame({'Familia': [FeatureExtractor.family(n) for n in names],
                               'Característica': names, 'Valor': result.features[0]}),
                 hide_index=True, use_container_width=True, height=280)


def _compare_models(service, image, fruit):
    results = {role: service.analyze(image, fruit, role) for role in ROLES}
    st.dataframe(pd.DataFrame([{
        'Configuración': ROLES[role], 'Algoritmo': METHODS[r.artifact['method']],
        'Preprocesamiento': MODES[r.artifact['mode']], 'Dimensiones': r.artifact['components'],
        'Resultado': LABELS[r.prediction], 'Evidencia': round(r.score, 3),
        'Medida de evidencia': r.score_name} for role, r in results.items()]),
        hide_index=True, use_container_width=True)
    votes = {r.prediction for r in results.values()}
    st.caption('Todos los modelos coinciden.' if len(votes) == 1 else
               'Los modelos no coinciden: conviene una inspección manual.')


def _compare_modes(service, image, size):
    factor = st.slider('Sensibilidad de zonas oscuras', 0.4, 0.95, 0.65, 0.05,
                       help='Fracción del brillo mediano bajo la cual un píxel se marca como oscuro. '
                            'Solo cambia esta visualización, no la predicción.')
    for column, mode in zip(st.columns(len(MODES)), MODES):
        processed = ImagePreprocessor(size, factor).process(image, mode)
        column.markdown(f'**{MODES[mode]}**')
        column.image(masked_rgb(processed), use_container_width=True, caption='Región analizada')
        column.image(spot_overlay(processed), use_container_width=True, caption='Signos candidatos')
        area = np.count_nonzero(processed['mask']) / processed['mask'].size
        column.caption(f'Área analizada: {percent(area)}')
