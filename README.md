# FrutiScan

**Integrantes:** Catalina Rojas, Emanuel Loza y Benjamín Cortés

Detección automática del deterioro visible en manzanas, plátanos y naranjas mediante visión por computador y
análisis de componentes principales (PCA). Laboratorio 3 de Programación Científica, Universidad Católica del Norte.

FrutiScan analiza solo el aspecto externo. No determina si una fruta es segura para el consumo.

## Ver la aplicación

Requiere Python 3.10, 3.11 o 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux o macOS
pip install -r requirements.txt
streamlit run app.py
```

La aplicación usa los modelos de `models/` y las tablas de `results/`; no vuelve a entrenar. Si muestra el aviso
**Resultados preliminares**, todavía falta ejecutar la experimentación con el dataset de Kaggle.

## Ejecutar la experimentación en el servidor UCN

### 1. Dataset

Descarga [Fruits Fresh and Rotten for Classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
y descomprímelo en `data/raw`. Desde el servidor:

```bash
mkdir -p data/raw
curl -L -o dataset.zip https://www.kaggle.com/api/v1/datasets/download/sriramr/fruits-fresh-and-rotten-for-classification
unzip -q dataset.zip -d data/raw
```

Si el servidor no permite esa descarga, baja el archivo desde el navegador y cópialo con `scp`. No importa cuántas
carpetas intermedias tenga: basta con que existan `train` y `test` con `freshapples`, `rottenapples`, `freshbanana`,
`rottenbanana`, `freshoranges` y `rottenoranges`.

### 2. Ejecución

```bash
nohup bash scripts/run_server.sh > salida.txt 2>&1 &
tail -f salida.txt
```

En un servidor compartido conviene limitar los procesos: `bash scripts/run_server.sh --jobs 4`.

Se generan `models/`, `results/` y `assets/pipeline_v2.png`. El archivo `results/run_info.json` registra equipo,
núcleos, fecha y duración, y la aplicación lo muestra en *Metodología y diseño → Servidor UCN*.

### 3. Traer los resultados

Desde tu computador, en la carpeta del proyecto:

```bash
scp -r usuario@servidor:ruta/del/proyecto/{models,results,assets} .
```

## Fotografías propias

1. Guarda las fotos en `data/propias/`, dentro de `freshapples`, `rottenapples`, `freshbanana`, `rottenbanana`,
   `freshoranges` o `rottenoranges`.
2. Ejecuta `python evaluate_own_photos.py`.
3. El resultado aparece en *Resultados y discusión → Aciertos y errores*.

Usa una sola fruta por foto e incluye algunas con poca luz, otro fondo u otra orientación. Estas fotos solo evalúan:
nunca se usan para entrenar.

## Estructura

| Ruta | Responsabilidad |
|---|---|
| `app.py`, `ui/` | Interfaz Streamlit |
| `src/predictor.py` | Análisis de imágenes nuevas |
| `src/dataset_loader.py` | Catálogo, duplicados y particiones por fotografía |
| `src/image_preprocessor.py` | Redimensionado, filtrado, segmentación y manchas |
| `src/feature_extractor.py` | 75 características de color, textura y manchas |
| `src/models.py` | KNN, SVM, detector de anomalías y explorador PCA |
| `src/experiment.py`, `main.py` | Búsqueda, evaluación y exportación |
| `src/diagrams.py`, `generate_diagrams.py` | Diagramas del pipeline y UML |
| `tests/` | Pruebas automáticas (`python -m pytest`) |

## Partición de los datos

El dataset trae copias rotadas, volteadas, trasladadas y con ruido de las mismas fotos, repartidas entre `train` y
`test`. FrutiScan agrupa esas copias por el nombre de la foto original y crea una partición 60/20/20 en la que ningún
grupo queda dividido. La partición original se conserva solo para medir cuánto infla los resultados.
