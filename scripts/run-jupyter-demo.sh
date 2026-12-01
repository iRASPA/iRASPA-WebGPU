#!/usr/bin/env bash
# Rebuild, ensure venv + pyiraspa, launch the demo notebook.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PATH="/opt/homebrew/bin:$PATH"

echo "==> Building JS bundle (copies into pyiraspa/static)..."
cd packages/iraspa-webgpu
npm install --silent
npm run build
cd "$ROOT"

if [[ ! -d .venv ]]; then
  echo "==> Creating .venv..."
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -e python/pyiraspa jupyter

echo "==> Launching Jupyter notebook..."
echo "    Run the cell, then drag to rotate."
jupyter notebook python/pyiraspa/notebooks/demo.ipynb
