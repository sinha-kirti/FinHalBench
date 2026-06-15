#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python - <<'PY'
import nltk
nltk.download('punkt', quiet=True)
PY
echo "Environment ready. Activate with: source .venv/bin/activate"
