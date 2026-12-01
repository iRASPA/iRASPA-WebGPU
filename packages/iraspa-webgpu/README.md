# iraspa-webgpu

WebGPU crystallographic viewer inspired by [iRASPA](https://github.com/iRASPA/iRASPA-QT).
Reads CIF/mmCIF (with space-group expansion), XYZ, POSCAR/CONTCAR, PDB, Gaussian cube
and CHGCAR, and renders balls-and-sticks, unit cells, supercells, isosurfaces and
trajectories.

Requires a browser with **WebGPU** support (Chrome/Edge 113+, Safari 18+).

## Install

```bash
npm install iraspa-webgpu
```

## Usage (ES module)

```html
<div id="viewer" style="width: 720px; height: 540px"></div>
<script type="module">
  import { Viewer } from "iraspa-webgpu";

  const cif = await fetch("structure.cif").then((r) => r.text());
  const viewer = await Viewer.create("viewer", { width: 720, height: 540, background: "white" });
  viewer.addModel(cif, "cif");
  viewer.setStyle({ sphere: { scale: 0.3 }, stick: { radius: 0.12 } });
  viewer.addUnitCell();
  viewer.zoomTo();
</script>
```

## Usage (script tag)

The IIFE build exposes a global `iRASPA`:

```html
<script src="https://cdn.jsdelivr.net/npm/iraspa-webgpu/dist/iraspa-webgpu.iife.js"></script>
<script>
  (async () => {
    const viewer = window.iRASPA.createViewer("viewer", { width: 720, height: 540 });
    await viewer.ready();
    viewer.addModel(cifText, "cif");
    viewer.zoomTo();
  })();
</script>
```

## Python / Jupyter

The same viewer is available in notebooks through
[`pyiraspa`](https://pypi.org/project/pyiraspa/).

Documentation and examples: <https://github.com/iRASPA/iRASPA-WebGPU>

## License

MIT
