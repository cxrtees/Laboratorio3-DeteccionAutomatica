# Guion del video de presentación

El video vale 50 % de la nota y debe presentarse usando la propia aplicación. El enunciado no fija duración; este
guion apunta a unos 10 minutos. Los datos entre [corchetes] se leen en la app con los resultados finales.

Antes de grabar:
- Ejecutar la experimentación en el servidor UCN y comprobar que **desapareció el aviso de resultados preliminares**.
- Evaluar al menos unas pocas fotografías propias.
- Tener lista una foto propia para la demostración.
- Repartir las secciones y explicarlas con palabras propias, sin leer.

| Tiempo | Página de la app | Qué explicar | Peso en la pauta |
|---|---|---|---|
| 0:00 | Introducción y datos | Problema, motivación, objetivos y alcance | 10 % |
| 1:00 | Introducción y datos, final | Dataset y fuga de datos: qué es y por qué se volvió a particionar | 15 % (metodología) |
| 2:00 | Metodología → Pipeline | Recorrer el diagrama de 1 a 6 con la imagen de ejemplo | 15 % |
| 3:30 | Metodología → Técnicas, Uso de PCA | Para qué sirve cada herramienta: OpenCV, NumPy, Pandas, PCA, Streamlit, servidor | 10 % |
| 4:30 | Metodología → Diseño de software, Servidor | Capas, clases principales y reutilización; registro de ejecución en el servidor | 5 % |
| 5:15 | Analizar una fruta | Demostración: fresca, deteriorada y foto propia; mover brillo y umbral; comparar modelos | 15 % |
| 6:45 | Control de un lote, Explorar PCA | Analizar varias fotos; cambiar k y ver la reconstrucción | (demostración) |
| 7:30 | Resultados | F1 final [valor e intervalo], aporte de PCA, preprocesamiento, fuga y un error analizado | 10 % + 10 % |
| 9:00 | Conclusiones | Hallazgos, objetivos cumplidos, limitaciones y mejoras | 10 % |

La claridad y el orden de toda la presentación valen otro 15 %.

## Preguntas que conviene saber responder

**¿Por qué no usaron la partición train/test de Kaggle?**
Porque hay copias de una misma foto en ambos lados. El modelo se evaluaría con imágenes que prácticamente ya vio.

**¿Por qué estandarizar antes de PCA?**
PCA sigue la varianza. Sin estandarizar dominarían las características con escala mayor, no las más informativas.

**¿PCA mejora el resultado?**
Responder con la comparación pareada de *Aporte de PCA*. Su principal aporte puede ser la compresión, no un mayor F1.

**¿Cómo funciona la detección de anomalías?**
Se ajusta PCA solo con fruta fresca. Una fruta deteriorada no sigue ese patrón, se reconstruye mal y su error supera el
umbral, fijado con un cuantil del error de fruta fresca en validación.

**¿Por qué la imagen completa no puede ser elegida?**
Podría acertar por el fondo de la foto y no por la fruta, y eso fallaría con fotos nuevas.

**¿Por qué un modelo por fruta?**
El mismo color significa cosas distintas: el pardo es esperable en un tallo, pero no en la cáscara de una naranja.

**¿Las zonas coloreadas son el deterioro exacto?**
No. Son reglas de color que ayudan a interpretar. El dataset no tiene máscaras para validarlas.

**¿Qué error es peor, un falso positivo o un falso negativo?**
Depende del uso. El falso negativo deja fruta dañada en el lote; el falso positivo desperdicia fruta buena. El umbral
del detector de anomalías permite ajustar ese equilibrio.
