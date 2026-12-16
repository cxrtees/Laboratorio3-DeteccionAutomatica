"""Exploración interactiva del espacio de componentes principales."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODES
from src.feature_extractor import FeatureExtractor
from ui.common import (BLUE, GRAY, analyzer, class_scatter, fruit_selector, image_input, number,
                       percent, show_chart, table)


def render():
    st.title('Explorar PCA')
    st.write('PCA busca las direcciones en que más varían las características. Aquí puedes ver cuánta '
             'información conserva cada componente, qué representa y dónde cae una imagen nueva.')
    fruit = fruit_selector('pca_fruit')
    explorer, mode = analyzer().explorer(fruit)
    st.caption(f'PCA ajustado solo con train. Preprocesamiento: {MODES[mode]}.')
    tabs = st.tabs(['Varianza y reconstrucción', 'Espacio PCA', 'Significado de los componentes'])
    with tabs[0]:
        _reconstruction(explorer, mode, fruit)
    with tabs[1]:
        _space(explorer, mode, fruit)
    with tabs[2]:
        _loadings(explorer)


def _image_features(mode, fruit, key):
    image = image_input(fruit, key)
    return None if image is None else analyzer().features(image, mode, 128)[1]


def _reconstruction(explorer, mode, fruit):
    cumulative = explorer.cumulative
    k = st.slider('Cantidad de componentes (k)', 1, len(cumulative),
                  int(np.searchsorted(cumulative, .9) + 1))
    columns = st.columns(3)
    columns[0].metric('Varianza conservada', percent(cumulative[k - 1]))
    columns[1].metric('Reducción de dimensión', percent(1 - k / len(explorer.names)))
    fig = go.Figure(go.Scatter(x=np.arange(1, len(cumulative) + 1), y=100 * cumulative, mode='lines',
                               line=dict(color=BLUE, width=2),
                               hovertemplate='%{x} componentes: %{y:.1f} %<extra></extra>'))
    fig.add_vline(x=k, line_dash='dash', line_color='#52645f', annotation_text=f'k = {k}')
    fig.update_yaxes(range=[0, 103])
    show_chart(fig, 'Componentes', 'Varianza acumulada (%)', height=300)
    st.markdown('**Reconstrucción de las características de una imagen**')
    X = _image_features(mode, fruit, 'reconstruct')
    if X is None:
        return
    rebuilt = explorer.reconstruct(X, k)
    z, z_rebuilt = (explorer.scaler.transform(v)[0] for v in (X, rebuilt))
    columns[2].metric('Error de esta imagen', number(np.mean((z - z_rebuilt) ** 2), 3),
                      help='Media de los cuadrados de las diferencias estandarizadas.')
    show_chart(go.Figure([
        go.Scatter(x=explorer.names, y=z, name='Original', line=dict(color=GRAY, width=3)),
        go.Scatter(x=explorer.names, y=z_rebuilt, name=f'Reconstruida con {k}',
                   line=dict(color=BLUE, width=2))]), y='Valor estandarizado')
    st.caption('Con más componentes ambas líneas se acercan. El detector de anomalías usa esta misma '
               'idea, pero con un PCA ajustado solo con frutas frescas: lo deteriorado se reconstruye mal.')


def _space(explorer, mode, fruit):
    scatter = table('pca_scatter')
    scatter = scatter[scatter.fruit == fruit]
    axes = [c for c in scatter.columns if c.startswith('PC')]
    columns = st.columns(2)
    x = columns[0].selectbox('Eje horizontal', axes, 0)
    y = columns[1].selectbox('Eje vertical', axes, 1)
    with st.expander('Ubicar una imagen en el gráfico', expanded=True):
        X = _image_features(mode, fruit, 'space')
    fig = class_scatter(scatter, x, y)
    if X is not None:
        point = explorer.project(X)[0]
        i, j = (int(axis[2:]) - 1 for axis in (x, y))
        fig.add_scatter(x=[point[i]], y=[point[j]], mode='markers', name='Tu imagen',
                        marker=dict(symbol='star', size=20, color='#17372f',
                                    line=dict(color='white', width=2)))
    ratio = explorer.pca.explained_variance_ratio_
    show_chart(fig, *(f'{a} ({percent(ratio[int(a[2:]) - 1])} de la varianza)' for a in (x, y)), height=460)
    st.caption('Cada punto es una imagen de test. Que las clases se superpongan en dos ejes no impide '
               'separarlas usando más componentes.')


def _loadings(explorer):
    component = st.selectbox('Componente', range(8), format_func=lambda i: f'PC{i + 1}')
    weights = pd.Series(explorer.pca.components_[component], explorer.names)
    top = weights[weights.abs().nlargest(12).index].sort_values()
    show_chart(go.Figure(go.Bar(x=top.values, y=top.index, orientation='h', marker_color=BLUE,
                                hovertemplate='%{y}: %{x:.3f}<extra></extra>')),
               'Peso en el componente', height=420)
    share = (weights ** 2).groupby(FeatureExtractor.family).sum().sort_values(ascending=False)
    st.markdown(f'**PC{component + 1}** explica {percent(explorer.pca.explained_variance_ratio_[component])} '
                'de la varianza. Su composición es: '
                + ', '.join(f'{name.lower()} {percent(value, 0)}' for name, value in share.items()) + '.')
    st.caption('Características con pesos de igual signo crecen juntas; con signo opuesto, una baja '
               'cuando la otra sube.')
