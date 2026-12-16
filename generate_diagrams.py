"""Regenera los diagramas de assets/ a partir de los resultados y del archivo UML."""
from pathlib import Path
import shutil
import subprocess

from src.diagrams import draw_pipeline

if __name__ == '__main__':
    if Path('results/samples.csv').exists():
        draw_pipeline('results', 'models', 'assets/pipeline_v2.png')
        print('assets/pipeline_v2.png actualizado')
    else:
        print('Sin resultados: primero ejecuta main.py')
    if shutil.which('dot'):
        subprocess.run(['dot', '-Tpng', '-Gdpi=130', 'assets/uml.dot', '-o', 'assets/uml_v2.png'],
                       check=True)
        print('assets/uml_v2.png actualizado')
