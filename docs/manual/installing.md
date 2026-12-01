# Installing
\page installing Installing

## Requirements

- **WebGPU** browser (Chrome/Edge 113+, Safari 18+)
- Node 18+ to build the JavaScript library
- Python 3.9+ for Jupyter (`pyiraspa`)

## Build the WebGPU library

From the repository root:

```bash
cd packages/iraspa-webgpu
npm install
npm run build
```

The build writes ESM and IIFE bundles and copies the IIFE into `python/pyiraspa/pyiraspa/static/` and `examples/web/`.

## Install pyiraspa (editable)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e python/pyiraspa
```

Optional Jupyter kernel helpers:

```bash
./scripts/run-jupyter-demo.sh
```

## Web demo without Python

```bash
./scripts/run-web-demo.sh
# → http://localhost:5173/web/iife.html
```
