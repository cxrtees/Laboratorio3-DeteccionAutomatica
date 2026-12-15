from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.image_preprocessor import ImagePreprocessor
from src.feature_extractor import FeatureExtractor

ROOT = Path(__file__).resolve().parent
FRUITS = {
    'apples': 'Manzana',
    'banana': 'Plátano',
    'oranges': 'Naranja'
}

ROLES = {
    'selected': 'Mejor modelo según validación',
    'supervised': 'Mejor clasificador supervisado',
    'supervised_pca': 'Mejor clasificador con PCA',
    'anomaly': 'Detección de anomalías PCA'
}

TEST_ROLES = {
    'baseline': 'Sin PCA',
    'supervised_pca': 'Supervisado con PCA',
    'anomaly': 'Detección de anomalías',
    'selected': 'Modelo seleccionado'
}

MODES = {
    'whole': 'Imagen completa',
    'segmented': 'Imagen segmentada'
}

METHODS = {
    'KNN': 'KNN',
    'SVM': 'SVM',
    'Anomaly': 'Anomalías PCA'
}

METRICS = {
    'accuracy': 'Exactitud',
    'precision': 'Precisión',
    'recall': 'Sensibilidad',
    'f1': 'F1-score'
}

st.set_page_config(
    page_title='FrutiScan | Laboratorio 3',
    page_icon='🍎',
    layout='wide'
)


def pca_label(value):
    if pd.isna(value) or str(value).lower() == 'none':
        return 'Sin PCA'

    return f'{float(value):.0%}'


def display_metrics(df):
    # Formato de presentación sin modificar los datos originales.
    shown = df.copy()

    for column, labels in [
        ('role', TEST_ROLES),
        ('method', METHODS),
        ('mode', MODES)
    ]:
        if column in shown:
            shown[column] = shown[column].replace(labels)

    if 'pca' in shown:
        shown['pca'] = shown['pca'].map(pca_label)

    for column in [
        *METRICS,
        'balanced_accuracy',
        'validation_f1'
    ]:
        if column in shown:
            shown[column] = shown[column].map(
                lambda x: f'{x:.2%}'
            )

    for column in ['fit_seconds', 'predict_seconds']:
        if column in shown:
            shown[column] = shown[column].round(4)

    return shown.rename(columns={
        'fruit': 'Fruta',
        'role': 'Configuración',
        'method': 'Algoritmo',
        'mode': 'Preprocesamiento',
        'pca': 'Varianza objetivo PCA',
        'parameter': 'Parámetro',
        'components': 'Dimensiones',
        'fit_seconds': 'Ajuste (s)',
        'predict_seconds': 'Predicción (s)',
        'balanced_accuracy': 'Exactitud balanceada',
        'validation_f1': 'F1 de validación',
        'tn': 'VN',
        'fp': 'FP',
        'fn': 'FN',
        'tp': 'VP',
        **METRICS
    })


@st.cache_data
def table(name, modified):
    return pd.read_csv(
    ROOT / 'results' / f'{name}.csv',
    encoding='utf-8'
)


def read_table(name):
    path = ROOT / 'results' / f'{name}.csv'
    return table(name, path.stat().st_mtime_ns) if path.exists() else None


@st.cache_resource
def load_model(fruit, role, modified):
    return joblib.load(ROOT / 'models' / f'{fruit}_{role}.joblib')


def model_for(fruit, role):
    path = ROOT / 'models' / f'{fruit}_{role}.joblib'
    return load_model(fruit, role, path.stat().st_mtime_ns) if path.exists() else None


def require_results(name):
    df = read_table(name)
    if df is None:
        st.warning('Primero ejecuta python main.py en el servidor UCN para generar los resultados.')
        st.stop()
    return df


st.title('FrutiScan · Deterioro visible en frutas')
page = st.sidebar.radio('Sección', ['Analizar fruta', 'Introducción y datos', 'Metodología y diseño',
                                    'Resultados y discusión', 'Conclusiones y referencias'])
if page == 'Analizar fruta':
    st.caption('Selecciona el tipo de fruta. El sistema no identifica automáticamente la especie ni determina inocuidad.')
    fruit = st.selectbox('Fruta', list(FRUITS), format_func=FRUITS.get)
    role = st.selectbox('Modelo', list(ROLES), format_func=ROLES.get)
    artifact = model_for(fruit, role)
    if artifact is None:
        st.info('Aún no hay modelos entrenados. Ejecuta python main.py antes de analizar imágenes.')
        st.stop()
    source = st.radio('Origen de la imagen', ['Subir fotografía', 'Muestra del conjunto de prueba'], horizontal=True)
    image = None
    if source == 'Subir fotografía':
        upload = st.file_uploader('Imagen JPG o PNG', type=['jpg', 'jpeg', 'png'])
        if upload:
            image = cv2.imdecode(np.frombuffer(upload.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                st.error('No se pudo leer la imagen.')
    else:
        catalog = read_table('catalog')
        if catalog is not None:
            samples = catalog[(catalog.fruit == fruit) & (catalog.split == 'test')].groupby('label').head(10)
            if not samples.empty:
                choice = st.selectbox('Muestra', samples.path.tolist())
                image = cv2.imread(str(ROOT / 'data/raw' / choice))
                if image is None:
                    st.warning('La muestra no está disponible en data/raw. Puedes subir una imagen propia.')
                else:
                    actual = int(samples.loc[samples.path == choice, 'label'].iloc[0])
                    st.caption(f'Etiqueta del dataset: {"deteriorada" if actual else "fresca"}.')
    if image is not None:
        prep = ImagePreprocessor(artifact['size']).process(image, artifact['mode'] == 'segmented')
        extractor = FeatureExtractor()
        X = extractor.extract(prep).reshape(1, -1)
        model = artifact['model']
        prediction = int(model.predict(X)[0])
        cols = st.columns(4)
        cols[0].image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption='Original', use_container_width=True)
        cols[1].image(cv2.cvtColor(prep['bgr'], cv2.COLOR_BGR2RGB), caption='Redimensionada', use_container_width=True)
        cols[2].image(prep['mask'], caption='Región analizada', use_container_width=True)
        overlay = prep['bgr'].copy()
        overlay[prep['dark'] > 0] = (0, 0, 255)
        cols[3].image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption='Regiones oscuras (heurística)', use_container_width=True)
        if prep['fallback']:
            st.warning('No se logró aislar suficientemente la fruta; se analiza la imagen completa.')
        if prediction:
            st.warning('Clasificación: fruta potencialmente deteriorada.')
        else:
            st.success('Clasificación: fruta visualmente fresca.')
        c1, c2, c3 = st.columns(3)
        c1.metric('Método', artifact['method'])
        c2.metric('Dimensiones del modelo', artifact['components'])
        c3.metric('Fracción oscura', f'{X[0,-1]*100:.1f}%')
        if artifact['method'] == 'Anomaly':
            c1, c2 = st.columns(2)
            c1.metric('Error de reconstrucción', f'{model.score_samples(X)[0]:.4f}')
            c2.metric('Umbral calibrado', f'{model.threshold_:.4f}')
        st.caption('Las regiones oscuras son un indicador de intensidad, no una localización validada del deterioro.')
        with st.expander('Características de color y textura'):
            st.bar_chart(pd.DataFrame(X[0,:48].reshape(3,16).T, columns=['H','S','V']))
            st.dataframe(pd.DataFrame({'característica': extractor.names(), 'valor': X[0]}), hide_index=True)
elif page == 'Introducción y datos':
    st.markdown('''La inspección visual manual de frutas puede ser repetitiva y subjetiva. El proyecto estudia si las características de color y textura permiten distinguir frutas frescas de deterioradas mediante visión por computador y PCA.

**Objetivo general:** desarrollar y evaluar un sistema de clasificación del estado visual de manzanas, plátanos y naranjas.

**Datos:** Fruits Fresh and Rotten for Classification (Kaggle). Se utilizan las etiquetas y particiones originales train/test, con validación extraída de train. Se eliminan duplicados exactos y se excluyen archivos ilegibles. No se garantiza que no existan fotografías aumentadas o casi duplicadas del mismo ejemplar.''')
    df = read_table('distribution')
    if df is not None:
        st.dataframe(df, hide_index=True)
        plot = df.assign(group=df.fruit + ' / ' + df.split).pivot_table(index='group', columns='label', values='count', fill_value=0)
        st.bar_chart(plot.rename(columns={0:'Fresca', 1:'Deteriorada'}))
    st.markdown('[Dataset de referencia](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)')

elif page == 'Metodología y diseño':

    st.subheader('1. Pipeline metodológico')

    st.image(
        str(ROOT / 'assets/pipeline_v2.png'),
        use_container_width=True
    )

    st.markdown('''
Las imágenes se catalogan mediante Pandas y se validan mediante hashes SHA-256 y lectura con OpenCV.

Se comparan dos formas de preprocesamiento: imagen completa y región segmentada mediante HSV y operaciones morfológicas. NumPy y LBP permiten representar cada imagen mediante 67 características de color, textura e intensidad.

Los modelos se ajustan por tipo de fruta. Se estandarizan las características y se evalúan KNN y SVM con y sin PCA, considerando objetivos de varianza del 80 %, 90 % y 95 %.

También se estudia un detector de anomalías ajustado exclusivamente con frutas frescas, cuyo umbral se calibra con muestras frescas de validación.

La selección de configuraciones se fundamenta en el F1-score de validación, utilizando exactitud balanceada y menor dimensionalidad como criterios de desempate. El conjunto de prueba se reserva para la evaluación final.
''')

    st.markdown(
        '**Error de reconstrucción utilizado por el detector de anomalías:**'
    )

    st.latex(
        r'E(x)=\frac{1}{d}\sum_{j=1}^{d}(z_j-\hat z_j)^2'
    )

    st.caption(
        'z representa las características estandarizadas y '
        'ẑ su reconstrucción mediante PCA. Un error superior '
        'al umbral indica una posible anomalía.'
    )

    st.subheader('2. Diseño de software (UML)')

    st.image(
        str(ROOT / 'assets/uml_v2.png'),
        use_container_width=True
    )

    st.markdown('''
La arquitectura separa la experimentación, el procesamiento de imágenes, el modelado, la evaluación y la interfaz de usuario.

Los componentes de visión se reutilizan durante el entrenamiento y la predicción.
''')

    st.dataframe(
        pd.DataFrame([
            (
                'DatasetLoader',
                'Cataloga imágenes, elimina duplicados exactos y genera validación.'
            ),
            (
                'ImagePreprocessor',
                'Redimensiona, convierte espacios de color y genera máscaras.'
            ),
            (
                'FeatureExtractor',
                'Extrae las 67 características numéricas de cada imagen.'
            ),
            (
                'supervised_model()',
                'Construye un pipeline con escalado, PCA opcional y KNN o SVM.'
            ),
            (
                'PCAAnomalyDetector',
                'Ajusta PCA con frutas frescas, calibra el umbral y detecta anomalías.'
            ),
            (
                'metrics()',
                'Calcula métricas de clasificación y matriz de confusión.'
            ),
            (
                'main.py',
                'Coordina la experimentación y exporta modelos y resultados.'
            ),
            (
                'app.py',
                'Integra la interfaz, la predicción y la visualización de resultados.'
            )
        ], columns=['Componente', 'Responsabilidad']),
        hide_index=True,
        use_container_width=True
    )

    st.subheader('3. Interacción con la aplicación')

    st.image(
        str(ROOT / 'assets/interaccion_v2.png'),
        use_container_width=True
    )

    st.markdown('''
El usuario selecciona la especie de fruta y el modelo, y proporciona una imagen.

Streamlit recupera el modelo entrenado y aplica el mismo preprocesamiento y extracción de características utilizados durante la experimentación.

La aplicación muestra la clasificación y los indicadores visuales sin volver a entrenar el modelo.
''')


elif page == 'Resultados y discusión':

    test = require_results('test_metrics')
    val = require_results('validation_metrics')

    fruit = st.selectbox(
        'Fruta',
        list(FRUITS),
        format_func=FRUITS.get
    )

    t = test[test.fruit == fruit].copy()
    v = val[val.fruit == fruit].copy()

    t = t.set_index('role').loc[list(TEST_ROLES)].reset_index()

    # ==========================================
    # EVALUACIÓN FINAL
    # ==========================================

    st.subheader('Evaluación final (test)')

    columns = [
        'role', 'method', 'mode', 'pca', 'components',
        'accuracy', 'precision', 'recall', 'f1',
        'predict_seconds'
    ]

    st.dataframe(
        display_metrics(t[columns]),
        hide_index=True,
        use_container_width=True
    )

    # Gráfico de barras agrupadas
    fig, ax = plt.subplots(figsize=(11, 4.5))

    x = np.arange(len(t))
    width = 0.19

    colors = [
        '#2563eb',
        '#0f766e',
        '#b45309',
        '#7c3aed'
    ]

    for i, (metric, label) in enumerate(METRICS.items()):

        values = t[metric].to_numpy() * 100

        bars = ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=label,
            color=colors[i]
        )

        for bar, value in zip(bars, values):

            inside = value >= 94

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value - 1.5 if inside else value + 1,
                f'{value:.1f}',
                ha='center',
                va='top' if inside else 'bottom',
                color='white' if inside else '#222222',
                fontsize=8
            )

    ax.set_xticks(x, [
        'Sin PCA',
        'Supervisado\ncon PCA',
        'Detección de\nanomalías',
        'Modelo\nseleccionado'
    ])

    ax.set_ylim(0, 100)
    ax.set_ylabel('Valor de la métrica (%)')
    ax.set_yticks(np.arange(0, 101, 20))

    ax.grid(axis='y', alpha=0.22)
    ax.set_axisbelow(True)

    ax.legend(
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False
    )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        'Cada barra representa una métrica independiente. '
        'El modelo seleccionado puede coincidir con una de '
        'las tres alternativas evaluadas.'
    )

    # ==========================================
    # INTERPRETACIÓN CIENTÍFICA
    # ==========================================

    base = t[t.role == 'baseline'].iloc[0]
    pca = t[t.role == 'supervised_pca'].iloc[0]
    anomaly = t[t.role == 'anomaly'].iloc[0]
    sel = t[t.role == 'selected'].iloc[0]

    alternatives = t[t.role != 'selected']

    best_f1 = alternatives.f1.max()

    leaders = alternatives[
        np.isclose(
            alternatives.f1,
            best_f1,
            rtol=0,
            atol=1e-10
        )
    ]

    names = ', '.join(
        TEST_ROLES[role] for role in leaders.role
    )

    reduction = 100 * (
        1 - pca.components / base.components
    )

    delta = 100 * (pca.f1 - base.f1)

    best_sup = max(base.f1, pca.f1)

    st.markdown('#### Interpretación de los resultados')

    st.markdown(
        f'**Comparación de modelos.** Para '
        f'{FRUITS[fruit].lower()}, la configuración o '
        f'configuraciones con mayor F1-score en prueba '
        f'corresponden a {names} ({best_f1:.2%}). '
        f'La sensibilidad mide la proporción de frutas '
        f'deterioradas correctamente identificadas.'
    )

    st.markdown(
        f'**Aporte de PCA.** La representación se reduce '
        f'de {int(base.components)} a {int(pca.components)} '
        f'dimensiones ({reduction:.1f}% de reducción). '
        f'El F1-score cambia de {base.f1:.2%} a '
        f'{pca.f1:.2%} ({delta:+.2f} puntos porcentuales). '
        f'Esta comparación reúne las mejores configuraciones '
        f'con y sin PCA, que pueden diferir en algoritmo o '
        f'preprocesamiento; por ello no aísla el efecto de PCA.'
    )

    if anomaly.f1 < best_sup - 1e-10:

        comparison = (
            'inferior al mejor clasificador supervisado'
        )

    elif anomaly.f1 > best_sup + 1e-10:

        comparison = (
            'superior al mejor clasificador supervisado'
        )

    else:

        comparison = (
            'equivalente al mejor clasificador supervisado'
        )

    st.markdown(
        f'**Detección de anomalías.** El detector alcanza '
        f'un F1-score de {anomaly.f1:.2%}, {comparison} '
        f'en el conjunto de prueba. '
        f'Su sensibilidad es {anomaly.recall:.2%}, con '
        f'{int(anomaly.fn)} frutas deterioradas clasificadas '
        f'como frescas. Este enfoque es complementario, '
        f'pues aprende los patrones de las frutas frescas '
        f'sin ajustar PCA con muestras deterioradas.'
    )

    st.markdown(
        f'**Modelo seleccionado.** Se eligió '
        f'{METHODS[sel.method]}, con '
        f'{MODES[sel["mode"]].lower()} y PCA: '
        f'{pca_label(sel.pca)}, por su desempeño en '
        f'validación (F1: {sel.validation_f1:.2%}). '
        f'En prueba obtuvo un F1-score de {sel.f1:.2%}. '
        f'La elección se realizó sin utilizar las métricas '
        f'de prueba.'
    )

    # ==========================================
    # MATRIZ DE CONFUSIÓN
    # ==========================================

    st.subheader('Matriz de confusión')

    role = st.selectbox(
        'Configuración',
        t.role.tolist(),
        format_func=TEST_ROLES.get
    )

    r = t[t.role == role].iloc[0]

    cm = np.array([
        [r.tn, r.fp],
        [r.fn, r.tp]
    ], dtype=int)

    fig, ax = plt.subplots(figsize=(4, 3))

    ax.imshow(cm, cmap='Blues')

    for i in range(2):
        for j in range(2):

            ax.text(
                j, i,
                str(cm[i, j]),
                ha='center',
                va='center',
                color=(
                    'white'
                    if cm[i, j] > cm.max() / 2
                    else 'black'
                )
            )

    ax.set_xticks([0, 1], ['Fresca', 'Deteriorada'])
    ax.set_yticks([0, 1], ['Fresca', 'Deteriorada'])

    ax.set_xlabel('Predicción')
    ax.set_ylabel('Etiqueta real')

    st.pyplot(fig)
    plt.close(fig)

    # ==========================================
    # VARIANZA EXPLICADA Y ESPACIO PCA
    # ==========================================

    st.subheader('Varianza explicada y espacio PCA')

    variance = require_results(
        'pca_variance'
    ).query('fruit == @fruit')

    st.line_chart(
        variance.set_index('component')['cumulative']
        .rename('Varianza acumulada')
    )

    scatter = require_results(
        'pca_scatter'
    ).query('fruit == @fruit')

    fig, ax = plt.subplots()

    for label, group in scatter.groupby('label'):

        ax.scatter(
            group.pc1,
            group.pc2,
            s=8,
            alpha=.55,
            label='Deteriorada' if label else 'Fresca'
        )

    ax.set(xlabel='PC1', ylabel='PC2')
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        'PCA exploratorio ajustado en entrenamiento; '
        'las muestras representadas corresponden a prueba.'
    )

    # ==========================================
    # EXPERIMENTOS EN VALIDACIÓN
    # ==========================================

    st.subheader('Experimentos en validación')

    method = st.selectbox(
        'Método',
        ['Todos', 'KNN', 'SVM', 'Anomaly'],
        format_func=lambda value: METHODS.get(value, value)
    )

    if method != 'Todos':
        v = v[v.method == method]

    st.dataframe(
        display_metrics(
            v.drop(columns='fruit')
            .sort_values('f1', ascending=False)
        ),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        'Parámetro: número de vecinos para KNN, '
        'C para SVM y cuantil del umbral para anomalías.'
    )

    # ==========================================
    # EJEMPLOS DE ACIERTOS Y ERRORES
    # ==========================================

    predictions = require_results('predictions')

    cases = predictions[
        (predictions.fruit == fruit) &
        (predictions.role == role)
    ]

    st.subheader('Ejemplos de aciertos y errores')

    good = cases[
        cases.actual == cases.predicted
    ].head(3)

    bad = cases[
        cases.actual != cases.predicted
    ].head(3)

    labels = {
        0: 'Fresca',
        1: 'Deteriorada'
    }

    for title, subset in [
        ('Aciertos', good),
        ('Errores', bad)
    ]:

        st.write(title)

        if subset.empty:

            st.caption(
                'No hay muestras de este tipo en la evaluación.'
            )

        for col, row in zip(
            st.columns(3),
            subset.itertuples()
        ):

            path = ROOT / 'data/raw' / row.path

            if path.exists():

                col.image(
                    str(path),
                    caption=(
                        f'Real: {labels[row.actual]} | '
                        f'Predicción: {labels[row.predicted]}'
                    ),
                    use_container_width=True
                )

            else:

                col.caption(row.path)

    st.caption(
        'La iluminación, las sombras, las variaciones '
        'naturales de las frutas y el fondo pueden influir '
        'en la clasificación; su efecto debe evaluarse '
        'empíricamente.'
    )


else:

    st.subheader('Conclusiones')

    # ==========================================
    # PRINCIPALES CONCLUSIONES
    # ==========================================

    st.markdown('### Principales conclusiones del trabajo')

    test = read_table('test_metrics')

    if test is None:

        st.info(
            'No se dispone de resultados experimentales '
            'para establecer conclusiones empíricas.'
        )

    else:

        selected = test[test.role == 'selected']

        baseline = test[
            test.role == 'baseline'
        ].set_index('fruit')

        with_pca = test[
            test.role == 'supervised_pca'
        ].set_index('fruit')

        reduction = 100 * (
            1 - with_pca.components / baseline.components
        )

        methods = ', '.join(
            METHODS[m]
            for m in sorted(selected.method.unique())
        )

        st.markdown(
            f'FrutiScan integra técnicas de visión por '
            f'computador y PCA para la clasificación del '
            f'deterioro visible en frutas. Los algoritmos '
            f'seleccionados mediante validación corresponden '
            f'a {methods}, con F1-score de prueba entre '
            f'{selected.f1.min():.2%} y '
            f'{selected.f1.max():.2%}.'
        )

        st.markdown(
            f'PCA permitió reducir entre '
            f'{reduction.min():.1f}% y '
            f'{reduction.max():.1f}% la dimensionalidad '
            f'de las mejores configuraciones supervisadas '
            f'con PCA, con F1-score de prueba entre '
            f'{with_pca.f1.min():.2%} y '
            f'{with_pca.f1.max():.2%}. '
            f'Su aporte consiste en una representación '
            f'más compacta, sin garantizar una mejora '
            f'de la clasificación en todos los casos.'
        )

        st.markdown(
            'La detección de anomalías mediante '
            'reconstrucción PCA constituye un enfoque '
            'complementario. Su desempeño depende del tipo '
            'de fruta y de la capacidad del modelo para '
            'representar los patrones de las muestras frescas.'
        )

    # ==========================================
    # OBJETIVOS, LIMITACIONES Y MEJORAS
    # ==========================================

    st.markdown('''
### Cumplimiento de los objetivos planteados

Se implementaron el procesamiento de imágenes, la extracción de características visuales, la reducción dimensional mediante PCA y los métodos de clasificación y detección de anomalías.

La aplicación Streamlit integra estas funcionalidades y permite explorar la evaluación experimental.

### Limitaciones de la solución desarrollada

- Sensibilidad a la iluminación, fondos, orientación y madurez de las frutas.
- Generalización a escenarios reales no establecida únicamente por el conjunto de prueba; pueden existir imágenes casi duplicadas.
- Alcance restringido a manzanas, plátanos y naranjas.
- Dificultad para detectar deterioros localizados y ausencia de máscaras de referencia para evaluar su ubicación.

La solución analiza exclusivamente el estado visual externo y no determina la seguridad alimentaria.

### Posibles mejoras y extensiones del trabajo

- Diversificar el dataset con fotografías reales y mejorar la separación de imágenes similares entre particiones.
- Mejorar la segmentación y los descriptores de regiones locales.
- Incorporar nuevas especies, niveles de deterioro y máscaras de referencia.
- Optimizar el procesamiento mediante técnicas de paralelismo.

### Referencias

- [Fruits Fresh and Rotten for Classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification).
- [Scikit-learn: PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
- [OpenCV: procesamiento de imágenes](https://docs.opencv.org/4.x/d7/da8/tutorial_table_of_content_imgproc.html).
- [Scikit-image: local binary pattern](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.local_binary_pattern).
- [Streamlit](https://docs.streamlit.io/).
''')

