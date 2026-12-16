"""Análisis del rendimiento global a partir de mediciones del servidor UCN."""
import plotly.graph_objects as go
import streamlit as st

from ui.common import BLUE, GRAY, number, percent, show_chart, table


def benchmark_data():
    data = table('benchmark', required=False)
    if data is None or data.empty:
        return None
    data = data[data.exit_status == 0].sort_values('workers').copy()
    baseline = data[data.workers == 1]
    if len(baseline) != 1 or data.workers.duplicated().any() or (data.wall_seconds <= 0).any():
        return None
    reference = baseline.iloc[0].wall_seconds
    data['speedup'] = reference / data.wall_seconds
    data['efficiency'] = data.speedup / data.workers
    data['reduction'] = 1 - data.wall_seconds / reference
    data['experiment_seconds'] = data.internal_seconds - data.preparation_seconds
    data['max_rss_mib'] = data.max_rss_kib / 1024
    return data


def benchmark_conclusion(data):
    best = data.loc[data.wall_seconds.idxmin()]
    stable = data.metrics_equal.eq(True).all()
    return (f'Con {int(best.workers)} trabajadores se obtuvo el menor tiempo observado '
            f'({number(best.wall_seconds)} s), con una reducción de {percent(best.reduction, 2)} '
            f'y un factor de aceleración de {number(best.speedup)} respecto a un trabajador. '
            + ('Las métricas predictivas y configuraciones registradas se mantuvieron iguales. '
               if stable else 'No todas las tablas predictivas coinciden con la referencia. ')
            + 'La comparación es exploratoria: se realizó una ejecución por configuración en un servidor compartido.')


def render_benchmark():
    st.markdown('#### Rendimiento computacional y paralelismo')
    data = benchmark_data()
    if data is None:
        st.info('No hay mediciones comparables de rendimiento disponibles.')
        return
    best = data.loc[data.wall_seconds.idxmin()]
    baseline = data.loc[data.workers == 1].iloc[0]
    labels = data.workers.astype(str)
    colors = [BLUE if n == best.workers else GRAY for n in data.workers]
    st.write('Se comparó el número de trabajadores de Joblib en el servidor UCN, manteniendo '
             'los hilos internos de las bibliotecas numéricas limitados a uno. '
             'La evaluación es global e independiente de la fruta seleccionada.')
    a, b, c = st.columns(3)
    a.metric('Trabajadores más rápidos', int(best.workers))
    b.metric('Aceleración', f'{number(best.speedup)}×')
    c.metric('Reducción temporal', percent(best.reduction, 2))
    fig = go.Figure(go.Bar(x=labels, y=data.wall_seconds, marker_color=colors,
                           text=data.wall_seconds.round(2), textposition='outside', cliponaxis=False))
    fig.update_yaxes(rangemode='tozero', range=[0, data.wall_seconds.max() * 1.15])
    show_chart(fig, 'Trabajadores Joblib', 'Tiempo total (s)')
    fig = go.Figure([
        go.Bar(x=labels, y=data.preparation_seconds, name='Preparación y extracción', marker_color=BLUE),
        go.Bar(x=labels, y=data.experiment_seconds, name='Experimentación y exportación', marker_color=GRAY)])
    show_chart(fig, 'Trabajadores Joblib', 'Tiempo interno (s)', barmode='stack')
    fig = go.Figure([go.Scatter(x=labels, y=data.speedup, name='Aceleración observada', mode='lines+markers', line=dict(color=BLUE)),
                     go.Scatter(x=labels, y=data.workers, name='Aceleración ideal', mode='lines+markers', line=dict(color=GRAY, dash='dot'))])
    show_chart(fig, 'Trabajadores Joblib', 'Speedup (T₁ / Tₚ)')
    fig = go.Figure(go.Bar(x=labels, y=100 * data.efficiency, marker_color=colors))
    fig.update_yaxes(range=[0, max(100, 100 * data.efficiency.max()) * 1.1])
    show_chart(fig, 'Trabajadores Joblib', 'Eficiencia paralela (%)')
    shown = data[['workers', 'wall_seconds', 'preparation_seconds', 'experiment_seconds', 'speedup',
                  'efficiency', 'cpu_percent', 'max_rss_mib', 'metrics_equal']].copy()
    shown['efficiency'] *= 100
    shown['metrics_equal'] = shown.metrics_equal.map({True: 'Iguales', False: 'Distintas'})
    st.dataframe(shown.rename(columns={'workers': 'Trabajadores', 'wall_seconds': 'Tiempo real (s)',
        'preparation_seconds': 'Preparación (s)', 'experiment_seconds': 'Experimentación (s)',
        'speedup': 'Speedup', 'efficiency': 'Eficiencia (%)', 'cpu_percent': 'CPU (%)',
        'max_rss_mib': 'RSS máximo (MiB)', 'metrics_equal': 'Métricas frente a 1 trabajador'}).round(2),
        hide_index=True, use_container_width=True)
    st.caption('Tiempo real y RSS máximo: GNU Time. Tiempos internos: run_info.json. El RSS máximo no equivale a la suma de memoria simultánea de todos los procesos.')
    st.markdown('#### Interpretación')
    prep_reduction = 1 - best.preparation_seconds / baseline.preparation_seconds
    st.markdown(benchmark_conclusion(data))
    st.markdown(f'La preparación y extracción pasó de {number(baseline.preparation_seconds)} a '
                f'{number(best.preparation_seconds)} s ({percent(prep_reduction, 2)} de reducción). '
                'Esta medición incluye la preparación del catálogo y las particiones, además de la extracción paralela.')
    more = data[data.workers > best.workers]
    if not more.empty and (more.wall_seconds > best.wall_seconds).all():
        st.markdown('Aumentar el número de trabajadores por encima de la configuración más rápida no aportó '
                    'mejoras adicionales. La sobrecarga de los procesos, el acceso a imágenes y las etapas '
                    'secuenciales son posibles explicaciones; no se ha aislado su efecto.')
    st.caption('La igualdad se verificó comparando las tablas de validación y prueba, excluyendo fit_seconds y predict_ms. '
               'No implica igualdad comprobada de las predicciones individuales ni de los vectores de características.')
