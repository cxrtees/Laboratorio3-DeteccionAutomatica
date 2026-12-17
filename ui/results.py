"""Resultados experimentales y su interpretación, calculada desde las tablas."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.benchmark import render_benchmark
from src.config import FRUITS, LABELS, METHODS, MODES, ROLES
from ui.common import (BLUE, GRAY, METRICS, bars, confusion_chart, fruit_selector, number, pca_label,
                       percent, rgb, sample_image, show_chart, show_table, table)

METRIC_COLORS = ('#2a78d6', '#d9641e', '#1b8a6b', '#9a5fc9')
KEYS = ['mode', 'method', 'parameter']


def render():
    st.title('Resultados y discusión')
    fruit = fruit_selector('results_fruit')
    test = table('test_metrics')
    validation = table('validation_metrics')
    test, validation = (df[df.fruit == fruit] for df in (test, validation))
    tabs = st.tabs(['Evaluación final', 'Aporte de PCA', 'Preprocesamiento', 'Fuga de datos',
                    'Aciertos y errores', 'Todos los experimentos', 'Rendimiento computacional'])
    with tabs[0]:
        _final(test, fruit)
    with tabs[1]:
        _pca(test, validation, fruit)
    with tabs[2]:
        _preprocessing(validation, fruit)
    with tabs[3]:
        _leakage(fruit)
    with tabs[4]:
        _examples(fruit)
    with tabs[5]:
        _all(validation)
    with tabs[6]:
        render_benchmark()


def pca_effect(validation):
    """Diferencia de F1 con y sin PCA a igualdad de las demás condiciones."""
    supervised = validation[validation.method != 'Anomaly']
    base = supervised[supervised.pca == 'none'].set_index(['fruit', *KEYS]).f1
    paired = supervised[supervised.pca != 'none'].copy()
    paired['delta'] = paired.f1 - paired.set_index(['fruit', *KEYS]).index.map(base)
    return paired


def _final(test, fruit):
    shown = test.assign(name=test.role.map(ROLES))
    bars(shown, 'name', [(m, label, c) for (m, label), c in zip(METRICS.items(), METRIC_COLORS)])
    show_table(test[['role', 'method', 'mode', 'pca', 'components', 'validation_f1', *METRICS,
                     'f1_low', 'f1_high', 'f1_original_photos', 'predict_ms']])
    roles = test.set_index('role')
    selected = roles.loc['selected']
    better = roles.drop('selected').f1.max() - selected.f1
    st.markdown(f'''
#### Interpretación
- **Modelo seleccionado: {METHODS[selected.method]}** con «{MODES[selected["mode"]]}» y
  {'sin PCA' if selected.pca == 'none' else f'PCA de {selected.components} componentes'}. Se eligió por su F1 de
  validación ({percent(selected.validation_f1)}) y obtiene **{percent(selected.f1)} en test**
  (IC 95 %: {percent(selected.f1_low)} a {percent(selected.f1_high)}).
- **Errores.** De {selected.fn + selected.tp} imágenes deterioradas, {selected.fn} pasaron como frescas. De
  {selected.tn + selected.fp} frescas, {selected.fp} se rechazaron por error. En control de calidad, el primer
  error deja fruta dañada en el lote; el segundo produce pérdida de fruta buena.
- **{'Otra configuración superó al modelo seleccionado en test' if better > 1e-9 else 'Ninguna alternativa superó al modelo seleccionado en test'}.**
  {f'La diferencia es de {number(100 * better)} puntos. La elección se mantiene, porque cambiarla mirando test invalidaría la evaluación.' if better > 1e-9 else 'La elección hecha en validación se sostiene con datos nuevos.'}
- **Generalización.** Entre validación y test el F1 cambia {number(100 * (selected.f1 - selected.validation_f1))} puntos.
''')
    role = st.selectbox('Matriz de confusión de', list(ROLES), format_func=ROLES.get)
    left, _ = st.columns([3, 2])
    with left:
        confusion_chart(roles.loc[role])


def _pca(test, validation, fruit):
    curve = table('component_curve')
    curve = curve[curve.fruit == fruit]
    st.markdown('#### ¿Cuántos componentes hacen falta?')
    fig = go.Figure([
        go.Scatter(x=curve.components, y=100 * curve.f1, name='F1 de validación', mode='lines+markers',
                   line=dict(color=BLUE, width=2), marker_size=8),
        go.Scatter(x=curve.components, y=100 * curve.variance, name='Varianza explicada',
                   mode='lines+markers', line=dict(color=GRAY, width=2, dash='dot'), marker_size=6)])
    fig.update_yaxes(range=[0, 104])
    show_chart(fig, 'Componentes', '%')
    best = curve.f1.max()
    enough = curve[curve.f1 >= best - .01].iloc[0]
    st.markdown(f'El mejor F1 de validación de la curva es {percent(best)}. Con **{int(enough.components)} componentes** '
                f'({percent(enough.variance)} de la varianza) ya se alcanza un resultado a menos de un punto del mejor. '
                'PCA ordena por varianza, no por utilidad para clasificar: por eso ambas curvas no avanzan juntas.')
    st.markdown('#### Comparación pareada con y sin PCA')
    st.write('Cada fila compara configuraciones idénticas (mismo preprocesamiento, algoritmo y parámetro), '
             'de modo que la diferencia se debe solo a PCA.')
    effect = pca_effect(validation)
    summary = effect.groupby(['method', 'pca']).agg(
        delta=('delta', 'mean'), worst=('delta', 'min'), best=('delta', 'max'),
        components=('components', 'mean')).reset_index()
    summary[['delta', 'worst', 'best']] *= 100
    st.dataframe(summary.assign(pca=summary.pca.map(pca_label)).rename(columns={
        'method': 'Algoritmo', 'pca': 'Varianza', 'delta': 'Cambio medio de F1 (puntos)',
        'worst': 'Peor caso', 'best': 'Mejor caso', 'components': 'Componentes (media)'}).round(2),
        hide_index=True, use_container_width=True)
    roles = test.set_index('role')
    base, reduced, anomaly = (roles.loc[r] for r in ('baseline', 'supervised_pca', 'anomaly'))
    mean = 100 * effect.delta.mean()
    meaning = ('prácticamente no altera' if abs(mean) < .5 else 'mejora' if mean > 0 else 'reduce')
    st.markdown(f'''
- **Efecto en la clasificación.** En promedio PCA {meaning} el F1 ({number(mean)} puntos en
  {len(effect)} comparaciones).
- **Compresión.** El mejor modelo con PCA usa {reduced.components} dimensiones en vez de {base.components}
  ({percent(1 - reduced.components / base.components)} menos). En test logra {percent(reduced.f1)}, frente a
  {percent(base.f1)} sin PCA.
- **Anomalías.** El detector, que aprende solo de frutas frescas, llega a {percent(anomaly.f1)}. Es útil cuando hay pocos
  ejemplos de deterioro, {'aunque queda por debajo de los clasificadores que sí ven ambas clases.' if anomaly.f1 < max(base.f1, reduced.f1) else 'y aquí iguala o supera a los clasificadores supervisados.'}
''')


def _preprocessing(validation, fruit):
    supervised = validation[validation.method != 'Anomaly']
    summary = supervised.groupby('mode').f1.agg(['mean', 'max']).reindex(list(MODES)).reset_index()
    summary['mode'] = summary['mode'].map(MODES)
    bars(summary, 'mode', [('mean', 'F1 medio', GRAY), ('max', 'Mejor F1', BLUE)], y_title='F1 de validación (%)')
    fallback = table('segmentation')
    fallback = fallback[fallback.fruit == fruit].set_index('mode').fallback_rate
    ranking = summary.sort_values('mean', ascending=False)
    whole = summary[summary['mode'] == MODES['whole']].iloc[0]
    segmented = ranking[ranking['mode'] != MODES['whole']].iloc[0]
    delta = 100 * (segmented['mean'] - whole['mean'])
    st.markdown(f'''
- La segmentación con mejor F1 medio es **{segmented["mode"]}** ({percent(segmented["mean"])}).
- Respecto de usar la imagen completa, el cambio medio es de {number(delta)} puntos.
  {'Aislar la fruta aporta información útil.' if delta > .5 else 'Que la imagen completa rinda igual o mejor sugiere que el fondo también contiene pistas de la clase. Esas pistas no sirven con fotos nuevas, por lo que se mantiene la segmentación.'}
- La segmentación falló, y se analizó la imagen entera, en {percent(fallback["hsv"])} de los casos con HSV y en
  {percent(fallback["otsu"])} con Otsu.
- Otsu sobre la saturación puede descartar moho blanco o gris, porque tiene poca saturación. Compruébalo en
  *Analizar una fruta → Comparar segmentaciones*.
''')


def _leakage(fruit):
    data = table('leakage_experiment')
    data = data[data.fruit == fruit].assign(
        partition=lambda d: d.partition.map({'original': 'Partición original', 'grouped': 'Por fotografía'}))
    st.write('La misma configuración se entrena y evalúa con las dos particiones.')
    bars(data, 'partition', [(m, label, c) for (m, label), c in zip(METRICS.items(), METRIC_COLORS)])
    if len(data) == 2:
        original, grouped = data.iloc[0], data.iloc[1]
        delta = 100 * (original.f1 - grouped.f1)
        st.markdown(
            f'Con la partición original el F1 es {percent(original.f1)}; al separar por fotografía es '
            f'{percent(grouped.f1)}. ' + (
                f'La diferencia de **{number(delta)} puntos** es desempeño aparente, coherente con la presencia '
                'de copias de las mismas fotos en train y test.' if delta > 0 else
                'En esta fruta la partición original no infla el resultado, pero la partición por fotografía '
                'sigue siendo la evaluación válida.')
            + ' Ambos conjuntos de test son distintos, por lo que la comparación es indicativa.')


def _examples(fruit):
    samples = table('samples')
    samples = samples[samples.fruit == fruit]
    st.caption('Imágenes de ejemplo incluidas con la aplicación, clasificadas con el modelo final. '
               'Las métricas de las otras pestañas se calculan con el conjunto de test completo.')
    for kind, title in (('error', 'Errores del modelo seleccionado'), ('correct', 'Aciertos')):
        st.markdown(f'#### {title}')
        rows = samples[samples.kind == kind]
        if kind == 'correct':
            rows = rows.groupby('actual').head(3)
        if rows.empty:
            st.write('No hay errores entre las imágenes de ejemplo de esta fruta.')
        for column, row in zip(st.columns(6), rows.itertuples()):
            column.image(rgb(sample_image(row.file)), use_container_width=True,
                         caption=f'Real: {LABELS[row.actual].lower()}. Predicha: {LABELS[row.predicted].lower()}')
    st.markdown('Para estudiar un error, abre *Analizar una fruta* y elige una muestra marcada como «caso difícil»: '
                'las etapas muestran si falló la segmentación o si la apariencia es realmente ambigua.')
    own = table('own_photos', required=False)
    st.markdown('#### Fotografías propias')
    if own is None:
        st.info('Aún no se han evaluado fotografías propias. Las instrucciones están en el README '
                '(`python evaluate_own_photos.py`).')
        return
    own = own[own.fruit == fruit]
    if own.empty:
        st.info('No hay fotografías propias de esta fruta.')
        return
    hits = int((own.actual == own.predicted).sum())
    st.markdown(f'El modelo acertó en **{hits} de {len(own)}** fotografías tomadas por el equipo, fuera del dataset.')
    st.dataframe(own.assign(actual=own.actual.map(LABELS), predicted=own.predicted.map(LABELS))[
        ['file', 'actual', 'predicted', 'score', 'fallback']].rename(columns={
            'file': 'Archivo', 'actual': 'Real', 'predicted': 'Predicha', 'score': 'Evidencia',
            'fallback': 'Segmentación fallida'}), hide_index=True, use_container_width=True)


def _all(validation):
    columns = st.columns(2)
    methods = columns[0].multiselect('Algoritmos', list(METHODS), list(METHODS), format_func=METHODS.get)
    modes = columns[1].multiselect('Preprocesamiento', list(MODES), list(MODES), format_func=MODES.get)
    shown = validation[validation.method.isin(methods) & validation['mode'].isin(modes)]
    show_table(shown.drop(columns=['fruit']).sort_values('f1', ascending=False))
    st.caption(f'{len(shown)} configuraciones evaluadas en validación. Parámetro: vecinos en KNN, C en SVM y '
               'cuantil del umbral en anomalías.')
