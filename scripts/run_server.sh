#!/usr/bin/env bash
# Prepara el entorno y ejecuta la experimentación completa en el servidor UCN.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/pip install --quiet -r requirements.txt

if [ ! -d data/raw ]; then
    echo "Falta el dataset en data/raw. Ver la sección 'Dataset' del README." >&2
    exit 1
fi

.venv/bin/python -m pytest -q
.venv/bin/python main.py --input data/raw "$@" 2>&1 | tee "experimento_$(hostname).log"
