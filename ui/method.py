"""Metodología, pipeline, diseño de software y entorno de ejecución."""
import pandas as pd
import streamlit as st

from src.config import ExperimentConfig
from ui.common import ROOT, run_info


def render():
    st.title('Metodología y diseño')
    tabs = st.tabs(['Pipeline', 'Técnicas y decisiones', 'Uso de PCA', 'Experimentación',
                    'Diseño de software', 'Servidor UCN'])
    for tab, section in zip(tabs, (_pipeline, _techniques, _pca, _experiments, _software, _server)):
        with tab:
            section()


def _pipeline():
    st.image(str(ROOT / 'assets/pipeline_v2.png'), use_container_width=True)
    st.caption('Las imágenes, matrices y gráficos del diagrama se generan con los datos y modelos del '
               'proyecto. Usa el botón de ampliar para ver el detalle.')


def _techniques():
    st.dataframe(pd.DataFrame([
        ('Redimensionar a 128 × 128', 'Vectores comparables y menor costo, sin deformar la fruta.'),
        ('Mediana y CLAHE', 'La mediana elimina ruido impulsivo; CLAHE compensa iluminación irregular.'),
        ('Espacio HSV', 'Separa el tono del brillo, más estable que RGB ante cambios de luz.'),
        ('Descartar bordes negros', 'Las copias rotadas del dataset tienen esquinas negras que se '
                                    'confundirían con fruta o con deterioro.'),
        ('Umbral HSV y Otsu', 'Dos formas de separar la fruta: umbrales fijos de saturación y brillo, o un '
                              'umbral automático sobre la saturación.'),
        ('Morfología y contorno mayor', 'Limpia píxeles sueltos, cierra huecos y conserva una sola región.'),
        ('Histogramas y estadísticos HSV', 'Resumen el color: pardeamiento, pérdida de saturación, zonas oscuras.'),
        ('LBP y GLCM', 'Miden la textura: arrugas, moho y rugosidad que el color no describe.'),
        ('Manchas superficiales', 'Fracción oscura, parda y clara grisácea; cantidad y tamaño de regiones '
                                  'mediante componentes conectados.'),
        ('KNN y SVM', 'Un método basado en similitud y otro en fronteras no lineales. Son adecuados para '
                      'pocos miles de muestras y no requieren aprendizaje profundo.'),
    ], columns=['Técnica', 'Por qué se utiliza']), hide_index=True, use_container_width=True, height=390)
    st.markdown('''
**Decisiones principales**
- **Un modelo por fruta.** El pardo es normal en algunas especies y señal de deterioro en otras.
- **Partición por fotografía original.** Evita evaluar con copias de imágenes ya vistas.
- **La imagen completa es solo una referencia.** Se compara, pero no puede ser elegida: un modelo podría acertar
  usando el fondo de la foto en vez de la fruta.
- **F1 como criterio.** Equilibra el deterioro que no se detecta con la fruta fresca rechazada por error.
''')


def _pca():
    st.markdown('PCA cumple tres funciones en FrutiScan:')
    st.markdown('''
1. **Reducción de dimensionalidad.** Las 75 características están correlacionadas. PCA las proyecta en k
   componentes no correlacionados antes de KNN o SVM.
2. **Detección de anomalías.** Un PCA ajustado solo con frutas frescas aprende cómo es una fruta normal. Si una
   imagen se reconstruye mal, se aparta de ese patrón.
3. **Análisis de patrones.** Los pesos de cada componente muestran qué características varían juntas
   (ver *Explorar PCA*).
''')
    st.latex(r'z=\frac{x-\mu}{\sigma}\qquad t=zW_k\qquad \hat z=tW_k^{\top}\qquad '
             r'E(x)=\frac{1}{d}\sum_{j=1}^{d}(z_j-\hat z_j)^2')
    st.caption('La media, la desviación y la matriz W se calculan solo con train. La estandarización es necesaria '
               'porque PCA es sensible a la escala. En el detector, z se limita a ±8 para que una característica '
               'casi constante no domine el error.')


def _experiments():
    config, info = ExperimentConfig(), run_info()
    total = info['configuraciones_por_fruta'] if info else '-'
    st.markdown(f'''
Se evalúan **{total} configuraciones por fruta**, combinando:

| Factor | Valores |
|---|---|
| Preprocesamiento | imagen completa (referencia), HSV, Otsu, mediana + CLAHE + HSV |
| Clasificadores | KNN con k = 3, 5, 9; SVM RBF con C = 1, 10 |
| PCA | sin PCA; {', '.join(f'{v:.0%}' for v in config.variances)} de la varianza |
| Anomalías | PCA con esas varianzas; umbral en el cuantil {', '.join(f'{q:.2f}' for q in config.quantiles)} |

1. Cada configuración se ajusta con **train**.
2. Se elige la de mayor F1 en **validación**; en empates, la de mayor exactitud balanceada y menos dimensiones.
3. Las elegidas se evalúan una sola vez en **test**, con un intervalo de confianza de 95 % obtenido por
   *bootstrap* de fotografías originales.

Además se estudia la cantidad de componentes, con el resto de la configuración fija, y el efecto de la fuga de
datos entre particiones.
''')


def _software():
    st.image(str(ROOT / 'assets/uml_v2.png'), use_container_width=True)
    st.markdown('''
El código se organiza en capas que dependen solo de las inferiores:
- **Interfaz (`app.py`, `ui/`)**: muestra controles y resultados. No contiene lógica de visión ni de modelos.
- **Lógica (`src/predictor.py`)**: `FruitAnalyzer` recibe una imagen y devuelve un `Analysis`.
- **Procesamiento y modelos (`src/`)**: clases reutilizadas tanto al entrenar como al predecir, lo que garantiza
  que una imagen nueva reciba el mismo tratamiento.
- **Experimentación (`main.py`, `src/experiment.py`)**: genera los modelos y tablas que consume la aplicación.

Rombo lleno: composición. Rombo vacío: agregación. Línea discontinua: dependencia de uso.
''')


def _server():
    st.markdown('La experimentación completa se ejecutó en el servidor de la UCN (equipo «enterprise») con 1, 2, 4, 8 y 16 '
                'procesos; los tiempos están en *Resultados y discusión*. La extracción de características se reparte '
                'entre los núcleos disponibles, porque cada imagen se procesa de forma independiente. Los '
                'clasificadores se ajustan en serie para que los tiempos sean comparables.')
    info = run_info()
    if info is None:
        st.warning('Aún no hay un registro de ejecución.')
        return
    st.markdown('**Registro de la ejecución que generó los modelos incluidos**')
    labels = {'inicio': 'Inicio', 'equipo': 'Equipo', 'sistema': 'Sistema', 'nucleos': 'Núcleos',
              'procesos_extraccion': 'Procesos de extracción', 'segundos_extraccion': 'Extracción (s)',
              'segundos_total': 'Tiempo total (s)', 'imagenes': 'Imágenes', 'python': 'Python'}
    st.dataframe(pd.DataFrame([(name, str(info[key])) for key, name in labels.items()],
                              columns=['Dato', 'Valor']), hide_index=True, use_container_width=True)
