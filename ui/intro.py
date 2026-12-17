"""Contexto, objetivos y datos."""
import streamlit as st

from src.config import FRUITS
from ui.common import BLUE, bars, percent, run_info, sample_image, rgb, table
from src.diagrams import ROTTEN, FRESH

DATASET = 'https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification'


def render():
    st.title('Detección automática del deterioro en frutas')
    st.caption('Integrantes: Catalina Rojas, Emanuel Loza y Benjamín Cortés')
    st.markdown('''
### Problema y motivación
En predios agrícolas, supermercados y centros de distribución, separar la fruta deteriorada es clave para
controlar la calidad y reducir pérdidas. Cuando se hace a simple vista es una tarea repetitiva, subjetiva
y sujeta a errores. FrutiScan estudia si una fotografía basta para apoyar esa decisión, a partir del color,
la textura y las manchas de la superficie.

### Objetivo general
Desarrollar un sistema capaz de identificar y clasificar frutas según su estado de conservación visual,
mediante visión por computador y análisis de componentes principales (PCA).

### Objetivos específicos
1. Preprocesar y segmentar imágenes de frutas.
2. Extraer características de color, textura y manchas superficiales.
3. Aplicar PCA para reducir la dimensionalidad e identificar patrones visuales.
4. Comparar métodos de clasificación y de detección de anomalías.
5. Medir el desempeño mediante experimentación.
6. Ofrecer una aplicación interactiva para analizar imágenes nuevas.
''')
    st.info('**Alcance:** FrutiScan identifica deterioro visible. No determina si la fruta es segura '
            'para el consumo.')
    _data()


def _data():
    st.markdown(f'''
### Datos
Se usa [Fruits Fresh and Rotten for Classification]({DATASET}) (Kaggle), con imágenes de manzanas,
plátanos y naranjas etiquetadas como frescas o deterioradas.
''')
    samples = table('samples')
    examples = samples[samples.kind == 'correct'].groupby(['fruit', 'actual']).head(1)
    for column, row in zip(st.columns(6), examples.itertuples()):
        column.image(rgb(sample_image(row.file)), use_container_width=True,
                     caption=f'{FRUITS[row.fruit]}: {"deteriorada" if row.actual else "fresca"}')
    df = table('distribution')
    info = run_info()
    columns = st.columns(3)
    columns[0].metric('Imágenes utilizadas', f'{df.images.sum():,}'.replace(',', '.'))
    columns[1].metric('Fotografías originales', f'{df.originals.sum():,}'.replace(',', '.'))
    columns[2].metric('Características por imagen', info['caracteristicas'])
    counts = df.groupby(['fruit', 'label']).images.sum().unstack()
    shares = counts.div(counts.sum(axis=1), axis=0).rename(columns={0: 'fresh', 1: 'rotten'}).reset_index()
    shares['fruit'] = shares.fruit.map(FRUITS)
    st.markdown('**Balance de clases por fruta**')
    bars(shares, 'fruit', [('fresh', 'Fresca', FRESH), ('rotten', 'Deteriorada', ROTTEN)],
         height=300, y_title='% de las imágenes')
    with st.expander('Cantidad de imágenes por partición'):
        st.dataframe(df.assign(fruit=df.fruit.map(FRUITS), label=df.label.map({0: 'Fresca', 1: 'Deteriorada'}))
                     .rename(columns={'fruit': 'Fruta', 'split': 'Partición', 'label': 'Clase',
                                      'images': 'Imágenes', 'originals': 'Fotografías originales'}),
                     hide_index=True, use_container_width=True)
    _leakage()


def _leakage():
    leakage = table('leakage')
    original = leakage[leakage.partition == 'original']
    share = (original.leaked_fraction * original.test_images).sum() / original.test_images.sum()
    st.markdown(f'''
#### Un problema en la partición original
El dataset incluye copias rotadas, volteadas, trasladadas y con ruido de las mismas fotografías, y esas copias
están repartidas entre `train` y `test`. En los datos procesados, **{percent(share)} de las imágenes de test
originales tiene una variante en train**. Evaluar así mide en parte memoria y no capacidad de generalizar.

Por eso FrutiScan vuelve a particionar por *fotografía original* (60 % train, 20 % validación, 20 % test): todas
las variantes de una foto quedan juntas. El efecto se cuantifica en *Resultados y discusión*.
''')
    wide = leakage.pivot(index='fruit', columns='partition', values='leaked_fraction').reset_index()
    wide['fruit'] = wide.fruit.map(FRUITS)
    bars(wide, 'fruit', [('original', 'Partición original', '#9db3ac'),
                         ('grouped', 'Partición por fotografía', BLUE)],
         height=300, y_title='% de test con una variante en train')
