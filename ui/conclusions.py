"""Conclusiones, basadas en las tablas de resultados, y referencias."""
import pandas as pd
import streamlit as st

from src.config import FRUITS, METHODS
from ui.common import bars, number, percent, table
from ui.common import BLUE, GRAY
from ui.results import pca_effect
from ui.benchmark import benchmark_data, benchmark_conclusion


def render():
    st.title('Conclusiones')
    test, validation = table('test_metrics'), table('validation_metrics')
    leakage = table('leakage_experiment')
    roles = {role: rows.set_index('fruit') for role, rows in test.groupby('role')}
    _findings(roles, validation, leakage)
    _objectives(roles)
    st.markdown('''
### Limitaciones
- El dataset tiene fondos mayormente limpios. Con fondos cargados o poca luz, la segmentación puede fallar.
- Las etiquetas son por imagen. Sin máscaras de referencia, las zonas marcadas como deterioro no se pueden validar.
- El detector de manchas confunde a veces reflejos, sombras y tallos con deterioro.
- Solo reconoce manzanas, plátanos y naranjas, y el usuario debe indicar cuál es.
- Agrupar por nombre de archivo separa las copias, pero no detecta dos fotos distintas de una misma fruta.
- Analiza lo visible: no detecta daño interno ni determina la seguridad del alimento.

### Mejoras y extensiones
- Reunir más fotografías propias en condiciones reales de bodega o supermercado.
- Anotar máscaras de deterioro para medir la localización y estimar severidad.
- Agregar grados intermedios de madurez y más especies.
- Comparar con una red neuronal preentrenada usando la misma partición por fotografía.

### Referencias
- Kalluri, S. R. (2018). *Fruits fresh and rotten for classification* [conjunto de datos]. Kaggle.
  [Enlace](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
- Jolliffe, I. T. y Cadima, J. (2016). Principal component analysis: a review and recent developments.
  *Philosophical Transactions of the Royal Society A, 374*(2065). [doi](https://doi.org/10.1098/rsta.2015.0202)
- Ojala, T., Pietikäinen, M. y Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture
  classification with local binary patterns. *IEEE TPAMI, 24*(7), 971-987.
  [doi](https://doi.org/10.1109/TPAMI.2002.1017623)
- Haralick, R. M., Shanmugam, K. y Dinstein, I. (1973). Textural features for image classification.
  *IEEE Transactions on Systems, Man, and Cybernetics, SMC-3*(6), 610-621.
  [doi](https://doi.org/10.1109/TSMC.1973.4309314)
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and
  Cybernetics, 9*(1), 62-66. [doi](https://doi.org/10.1109/TSMC.1979.4310076)
- Cortes, C. y Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*, 273-297.
  [doi](https://doi.org/10.1007/BF00994018)
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*, 2825-2830.
  [Enlace](https://jmlr.org/papers/v12/pedregosa11a.html)
- Chakraborty, D. *AgriVision*: auditoría de copias aumentadas en el dataset de Kaggle.
  [Enlace](https://github.com/DebalekhaChakraborty/AgriVision)
- Documentación de [OpenCV](https://docs.opencv.org/4.x/), [scikit-image](https://scikit-image.org/docs/stable/),
  [pandas](https://pandas.pydata.org/docs/) y [Streamlit](https://docs.streamlit.io/).
''')


def _findings(roles, validation, leakage):
    selected, base, reduced, anomaly = (roles[r] for r in ('selected', 'baseline', 'supervised_pca', 'anomaly'))
    chosen = ', '.join(f'{METHODS[selected.method[f]]} en {FRUITS[f].lower()}' for f in selected.index)
    weakest = selected.f1.idxmin()
    compression = 1 - reduced.components / base.components
    effect = 100 * pca_effect(validation).delta.mean()
    f1 = leakage.pivot(index='fruit', columns='partition', values='f1')
    inflation = 100 * (f1.original - f1.grouped).mean()
    st.markdown('### Principales conclusiones')
    chart = pd.DataFrame({'fruit': [FRUITS[f] for f in selected.index],
                          'selected': selected.f1.values, 'anomaly': anomaly.f1.values})
    bars(chart, 'fruit', [('selected', 'Modelo seleccionado', BLUE), ('anomaly', 'Detección de anomalías', GRAY)],
         height=300, y_title='F1 en test (%)')
    st.markdown(f'''
1. **El deterioro visible se puede reconocer con características clásicas.** Los modelos seleccionados ({chosen})
   alcanzan un F1 en test entre {percent(selected.f1.min())} y {percent(selected.f1.max())}. La fruta más difícil es
   {FRUITS[weakest].lower()}.
2. **PCA comprime la representación.** Reduce entre {percent(compression.min())} y {percent(compression.max())} las
   dimensiones. En comparaciones pareadas, el F1 cambia en promedio {number(effect)} puntos.
3. **La reconstrucción PCA permite detectar deterioro viendo solo fruta sana**, con un F1 entre
   {percent(anomaly.f1.min())} y {percent(anomaly.f1.max())}.
4. **La forma de evaluar importa.** Con la partición original el F1 es en promedio {number(abs(inflation))} puntos
   {'mayor' if inflation > 0 else 'menor'} que al separar por fotografía.
''')
    benchmark = benchmark_data()
    if benchmark is not None:
        st.markdown('5. **Rendimiento computacional.** ' + benchmark_conclusion(benchmark))


def _objectives(roles):
    selected = roles['selected']
    st.markdown('### Cumplimiento de los objetivos')
    st.dataframe(pd.DataFrame([
        ('Preprocesar y segmentar', 'Cuatro variantes implementadas y comparadas.'),
        ('Extraer características', '75 por imagen: color, textura y manchas.'),
        ('Aplicar PCA', 'Reducción, detección de anomalías y análisis de patrones.'),
        ('Comparar métodos', 'KNN, SVM y detección de anomalías, con y sin PCA.'),
        ('Evaluar el desempeño', f'F1 medio de {percent(selected.f1.mean())} en fotografías no vistas.'),
        ('Aplicación interactiva', 'Análisis individual, por lote y exploración de PCA.'),
    ], columns=['Objetivo', 'Evidencia']), hide_index=True, use_container_width=True)
