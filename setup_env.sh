#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python - <<'PYVERIFY'
import numpy, pandas, pyarrow, torch
print('Environment ready; torch:', torch.__version__)
print('MPS available:', torch.backends.mps.is_available())
PYVERIFY
printf '\nActivate later: source .venv/bin/activate\n'
