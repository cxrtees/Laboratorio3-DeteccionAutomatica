"""Control de calidad de varias fotografías a la vez."""
import pandas as pd
import streamlit as st

from src.config import FRUITS, LABELS
from src.diagrams import spot_overlay
from src.image_preprocessor import ImagePreprocessor
from ui.common import analyzer, fruit_selector, percent


def render():
    st.title('Control de un lote')
    st.write('Sube varias fotos de la misma fruta. FrutiScan estima cuántas presentan deterioro '
             'visible y cuáles conviene revisar a mano.')
    service = analyzer()
    fruit = fruit_selector('batch_fruit')
    limit = st.slider('Rechazo máximo aceptado del lote (%)', 0, 50, 10)
    uploads = st.file_uploader('Fotografías', type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)
    if not uploads:
        return
    rows, images = [], []
    for upload in uploads:
        image = ImagePreprocessor.decode(upload.getvalue())
        if image is None:
            st.error(f'No se pudo leer {upload.name}; se omite.')
            continue
        result = service.analyze(image, fruit)
        rows.append({'Archivo': upload.name, 'Resultado': LABELS[result.prediction],
                     'Evidencia': round(result.score, 3),
                     'Segmentación': 'Revisar' if result.processed['fallback'] else 'Correcta'})
        images.append(spot_overlay(result.processed))
    if not rows:
        return
    df = pd.DataFrame(rows)
    rejected = (df.Resultado == LABELS[1]).mean()
    columns = st.columns(3)
    columns[0].metric('Fotografías', len(df))
    columns[1].metric('Con deterioro visible', int((df.Resultado == LABELS[1]).sum()))
    columns[2].metric('Rechazo estimado', percent(rejected))
    if 100 * rejected > limit:
        st.error(f'El lote de {FRUITS[fruit].lower()} supera el rechazo máximo de {limit} %.')
    else:
        st.success(f'El lote de {FRUITS[fruit].lower()} está dentro del rechazo máximo de {limit} %.')
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button('Descargar informe del lote (CSV)', df.to_csv(index=False).encode('utf-8-sig'),
                       'informe_lote.csv', 'text/csv')
    columns = st.columns(5)
    for i, (image, row) in enumerate(zip(images, rows)):
        columns[i % 5].image(image, caption=f'{row["Archivo"]}: {row["Resultado"]}',
                             use_container_width=True)
