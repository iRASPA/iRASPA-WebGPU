#!/usr/bin/env bash
# Generate Doxygen HTML docs into build/html/ (run from repo root or any cwd).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v doxygen >/dev/null 2>&1; then
  echo "error: doxygen not found. Install with: brew install doxygen" >&2
  exit 1
fi

doxygen docs/Doxyfile
echo "Documentation generated: $ROOT/build/html/index.html"
