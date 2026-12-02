# JavaScript / WebGPU API
\page web JavaScript / WebGPU API

## Create a viewer

```js
import { Viewer } from "iraspa-webgpu";

const viewer = await Viewer.create("#host", { width: 640, height: 480 });
viewer.addModel(cifText, "cif");
viewer.setStyle({ sphere: { scale: 0.25 }, stick: { radius: 0.12 } });
viewer.replicate(2, 1, 1);
viewer.addUnitCell();
viewer.setAxes(true);
viewer.setCellAxes(true);
viewer.setAmbientOcclusion(true, "medium");
viewer.setHDR(true, { exposure: 1.5 });
viewer.setMultisampling(); // anti-aliasing with the highest sample count (off by default)
viewer.setToolbar(true);
viewer.zoomTo();
```

Or use the IIFE build from `examples/web/iife.html` / `iraspa-webgpu.iife.js`.

## Common methods

| Method | Role |
|--------|------|
| `addModel(text, format)` | Load CIF/mmCIF/XYZ/PDB/POSCAR/CUBE/CHGCAR |
| `addCrystal(spec)` | Asymmetric unit + space group (native SymmetryKit expand) |
| `setStyle(style)` | `sphere`/`stick`, `vdw`, `licorice` |
| `replicate` / `setReplicas` | Supercell bake vs display copies |
| `addUnitCell` | Draw unit-cell edges |
| `setIsosurface({ opacity, color })` | Volume mesh appearance |
| `toXYZ` / `toCIF` / `pngURI` | Export |
| `removeAllModels` / `clear` | Reset |

## Rendering notes

- Atoms: **impostor spheres** (billboards) with corrected fragment depth
- Bonds: tessellated cylinders
- Depth: WebGPU `[0,1]` clip space
- Lighting: eye-space headlight (stable under orbit)
- AO: iRASPA-style object-space octahedral atlas (`low` / `medium` / `high`)
- HDR: `1 - exp2(-color * exposure)` tone map
- Isosurfaces: WebGPU histo-pyramid marching cubes with CPU fallback

Requires a WebGPU-capable browser.
