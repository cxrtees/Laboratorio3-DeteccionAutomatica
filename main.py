"""Punto de entrada de la experimentación. Debe ejecutarse en el servidor UCN."""
import argparse

from src.config import ExperimentConfig
from src.diagrams import draw_pipeline
from src.experiment import ExperimentRunner


def main():
    parser = argparse.ArgumentParser(description='Experimentación reproducible de FrutiScan')
    parser.add_argument('--input', default='data/raw', help='carpeta con el dataset descomprimido')
    parser.add_argument('--output', default='results')
    parser.add_argument('--models', default='models')
    parser.add_argument('--size', type=int, default=128, help='lado de la imagen procesada')
    parser.add_argument('--jobs', type=int, default=-1, help='procesos en paralelo (-1: todos)')
    parser.add_argument('--preliminary', action='store_true',
                        help='marca los resultados como prueba (muestra un aviso en la app)')
    args = parser.parse_args()
    if args.size < 32:
        parser.error('--size debe ser >= 32')
    runner = ExperimentRunner(ExperimentConfig(size=args.size), args.input, args.output,
                              args.models, args.jobs, args.preliminary)
    test = runner.run()
    draw_pipeline(args.output, args.models, 'assets/pipeline_v2.png')
    columns = ['fruit', 'role', 'method', 'mode', 'pca', 'components', 'accuracy', 'f1']
    print(test[columns].to_string(index=False))
    print('Resultados en', args.output, '| Modelos en', args.models)


if __name__ == '__main__':
    main()
