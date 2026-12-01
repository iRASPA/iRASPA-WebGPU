#!/usr/bin/env bash
# Rebuild iRASPA-WebGPU and open the browser smoke test.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PATH="/opt/homebrew/bin:$PATH"

echo "==> Building JS bundle..."
cd packages/iraspa-webgpu
npm install --silent
npm run build
cd "$ROOT"

echo "==> Starting static server on http://localhost:5173"
echo "    Open: http://localhost:5173/web/iife.html"
echo "    Drag to rotate (should follow the mouse)."
echo "    Ctrl+C to stop."
npx --yes serve examples -p 5173
