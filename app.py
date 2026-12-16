"""FrutiScan: punto de entrada de la aplicación (streamlit run app.py)."""
import streamlit as st

from ui import analyze, batch, conclusions, intro, method, pca, results
from ui.common import preliminary_notice

st.set_page_config(page_title='FrutiScan | Laboratorio 3', page_icon='🍎', layout='wide')

navigation = st.navigation({
    'Usar FrutiScan': [
        st.Page(analyze.render, title='Analizar una fruta', icon='🔍', url_path='analizar', default=True),
        st.Page(batch.render, title='Control de un lote', icon='📦', url_path='lote'),
        st.Page(pca.render, title='Explorar PCA', icon='🧭', url_path='pca')],
    'Sobre el proyecto': [
        st.Page(intro.render, title='Introducción y datos', icon='📖', url_path='introduccion'),
        st.Page(method.render, title='Metodología y diseño', icon='🧩', url_path='metodologia'),
        st.Page(results.render, title='Resultados y discusión', icon='📊', url_path='resultados'),
        st.Page(conclusions.render, title='Conclusiones', icon='✅', url_path='conclusiones')],
})
preliminary_notice()
navigation.run()
