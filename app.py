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
FRUITS = {'apples': 'Manzana', 'banana': 'Plátano', 'oranges': 'Naranja'}
ROLES = {'selected': 'Mejor modelo según validación', 'supervised': 'Clasificación supervisada',
         'supervised_pca': 'Mejor clasificador con PCA', 'anomaly': 'Detección de anomalías PCA'}
st.set_page_config(page_title='FrutiScan | Laboratorio 3', page_icon='🍎', layout='wide')


@st.cache_data
def table(name, modified):
    return pd.read_csv(ROOT / 'results' / f'{name}.csv')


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
    st.subheader('Pipeline de procesamiento')
    st.graphviz_chart((ROOT / 'assets/pipeline.dot').read_text())
    st.markdown('''OpenCV redimensiona las imágenes y genera una máscara heurística basada en HSV y operaciones morfológicas. NumPy calcula histogramas y estadísticas; LBP describe textura. Se comparan características de imagen completa frente a región segmentada. Se estandarizan las variables antes de ajustar PCA o los clasificadores. Se prueban KNN y SVM con y sin PCA, y detección de anomalías con PCA ajustado únicamente sobre muestras frescas. El umbral se calibra con muestras frescas de validación. La selección se basa en F1 de validación y el conjunto test queda reservado para la evaluación final.''')
    st.latex(r'E(x)=\frac{1}{d}\sum_{j=1}^{d}(z_j-\hat z_j)^2')
 #   st.subheader('Diseño de software (UML)')
 #   st.graphviz_chart((ROOT / 'assets/uml.dot').read_text())
 #   st.caption('Relaciones de uso entre módulos y clases; se distingue del flujo de datos anterior.')
elif page == 'Resultados y discusión':
    test = require_results('test_metrics')
    val = require_results('validation_metrics')
    fruit = st.selectbox('Fruta', list(FRUITS), format_func=FRUITS.get)
    t = test[test.fruit == fruit]
    v = val[val.fruit == fruit]
    st.subheader('Evaluación final (test)')
    st.dataframe(t[['role','method','mode','pca','components','accuracy','precision','recall','f1','predict_seconds']], hide_index=True)
    st.bar_chart(t.set_index('role')[['accuracy','precision','recall','f1']])
    base, pca = t[t.role == 'baseline'].iloc[0], t[t.role == 'supervised_pca'].iloc[0]
    st.write(f'La diferencia observada de F1 entre el mejor modelo supervisado con PCA y el mejor sin PCA es {pca.f1-base.f1:+.3f}. Sus dimensiones son {pca.components} y {base.components}, respectivamente. Esta comparación reúne las mejores configuraciones de cada grupo, no aísla el efecto de PCA.')
    sel = t[t.role == 'selected'].iloc[0]
    st.write(f'La configuración seleccionada en validación es {sel.method}, modo {sel["mode"]}, PCA {sel.pca}; F1 de validación {sel.validation_f1:.3f} y F1 de test {sel.f1:.3f}.')
    st.subheader('Matriz de confusión')
    role = st.selectbox('Configuración', t.role.tolist())
    r = t[t.role == role].iloc[0]
    cm = np.array([[r.tn,r.fp],[r.fn,r.tp]], dtype=int)
    fig, ax = plt.subplots(figsize=(4,3))
    ax.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set_xticks([0,1], ['Fresca','Deteriorada']); ax.set_yticks([0,1], ['Fresca','Deteriorada'])
    ax.set_xlabel('Predicción'); ax.set_ylabel('Etiqueta real')
    st.pyplot(fig); plt.close(fig)
    st.subheader('Varianza explicada y espacio PCA')
    variance = require_results('pca_variance').query('fruit == @fruit')
    st.line_chart(variance.set_index('component')['cumulative'])
    scatter = require_results('pca_scatter').query('fruit == @fruit')
    fig, ax = plt.subplots()
    for label, group in scatter.groupby('label'):
        ax.scatter(group.pc1, group.pc2, s=8, alpha=.55, label='Deteriorada' if label else 'Fresca')
    ax.set(xlabel='PC1', ylabel='PC2'); ax.legend(); st.pyplot(fig); plt.close(fig)
    st.caption('PCA exploratorio ajustado en train; las muestras representadas corresponden a test.')
    st.subheader('Experimentos en validación')
    method = st.selectbox('Método', ['Todos','KNN','SVM','Anomaly'])
    if method != 'Todos':
        v = v[v.method == method]
    st.dataframe(v.sort_values('f1', ascending=False), hide_index=True)
    predictions = require_results('predictions')
    cases = predictions[(predictions.fruit == fruit) & (predictions.role == role)]
    st.subheader('Ejemplos de aciertos y errores')
    good = cases[cases.actual == cases.predicted].head(3)
    bad = cases[cases.actual != cases.predicted].head(3)
    for title, subset in [('Aciertos', good), ('Errores', bad)]:
        st.write(title)
        if subset.empty:
            st.caption('No hay muestras de este tipo en la evaluación.')
        for col, row in zip(st.columns(3), subset.itertuples()):
            path = ROOT / 'data/raw' / row.path
            if path.exists():
                col.image(str(path), caption=f'Real: {row.actual} | Pred: {row.predicted}', use_container_width=True)
            else:
                col.caption(row.path)
    st.caption('Etiquetas: 0 = fresca; 1 = deteriorada. Examinar sombras, variedad de fruta y fondo antes de atribuir causas a los errores.')
else:
    st.subheader('Conclusiones')
    test = read_table('test_metrics')
    if test is None:
        st.info('Pendiente de ejecutar los experimentos. No se han generado conclusiones empíricas.')
    else:
        for fruit, group in test.groupby('fruit'):
            sel = group[group.role == 'selected'].iloc[0]
            baseline = group[group.role == 'baseline'].iloc[0]
            pca = group[group.role == 'supervised_pca'].iloc[0]
            st.write(f'{FRUITS[fruit]}: se seleccionó {sel.method} por validación; obtuvo F1 de {sel.f1:.3f} en test. El mejor supervisado con PCA utilizó {pca.components} dimensiones frente a {baseline.components} sin PCA (F1: {pca.f1:.3f} frente a {baseline.f1:.3f}).')
    st.markdown('''**Limitaciones:** fondos no controlados, iluminación, madurez, ausencia de máscaras de deterioro y posibles imágenes casi duplicadas. La clasificación no evalúa seguridad alimentaria. Se recomienda validar con fotografías propias y documentar los errores observados antes de la entrega.

**Referencias**
- [Fruits Fresh and Rotten for Classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification).
- [Scikit-learn: PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
- [OpenCV: procesamiento de imágenes](https://docs.opencv.org/4.x/d7/da8/tutorial_table_of_content_imgproc.html).
- [Scikit-image: local binary pattern](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.local_binary_pattern).
- [Streamlit](https://docs.streamlit.io/).''')
