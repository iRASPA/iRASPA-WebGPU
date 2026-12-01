import type { Structure, VolumeGrid } from "../structure/structure";
import {
  cellVolume,
  defaultIsosurface,
  generateBonds,
} from "../structure/structure";
import { POSCARLineReader, readPOSCARHeader } from "./poscar";

function nextNonEmpty(lines: string[], start: number): [string, number] {
  let i = start;
  while (i < lines.length && !lines[i].trim()) i++;
  if (i >= lines.length) throw new Error("Unexpected end of CHGCAR");
  return [lines[i].trim(), i + 1];
}

/**
 * VASP CHGCAR / LOCPOT / ELFCAR (iRASPA SKCHGCARParser).
 * POSCAR header + nx ny nz + density (x inner, z outer).
 * Values stored as density = CHGCAR_value / cell_volume so isolevel≈average works.
 */
export function parseCHGCAR(text: string): Structure {
  // the POSCAR header, read as parsePOSCAR reads it (whole-token numbers,
  // a negative scaling factor as the cell volume, scaled Cartesian positions)
  const reader = new POSCARLineReader(text, "CHGCAR");
  const { cell, atoms } = readPOSCARHeader(reader, "CHGCAR");
  const lines = reader.lines;
  let i = reader.position;
  let line: string;
  const vol = cellVolume(cell);
  const invVol = vol > 1e-30 ? 1 / vol : 1;

  // Blank line then nx ny nz (may be on next non-empty)
  [line, i] = nextNonEmpty(lines, i);
  let dims = line.split(/\s+/).filter(Boolean).map((t) => parseInt(t, 10));
  if (dims.length < 3 || !dims.every((d) => Number.isFinite(d) && d > 0)) {
    // Sometimes an empty "augmentation" marker — try again
    [line, i] = nextNonEmpty(lines, i);
    dims = line.split(/\s+/).filter(Boolean).map((t) => parseInt(t, 10));
  }
  if (dims.length < 3) throw new Error("CHGCAR missing grid dimensions");
  const nx = dims[0];
  const ny = dims[1];
  const nz = dims[2];
  const expected = nx * ny * nz;

  const rest = lines.slice(i).join(" ");
  const nums = rest.trim().split(/\s+/).filter(Boolean);
  if (nums.length < expected) {
    throw new Error(
      `CHGCAR density short: got ${nums.length}, expected ${expected}`,
    );
  }

  const values = new Float32Array(expected);
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let index = 0;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const raw = parseFloat(nums[index]);
        const density = raw * invVol;
        values[index] = density;
        if (density < min) min = density;
        if (density > max) max = density;
        sum += density;
        index++;
      }
    }
  }

  const volume: VolumeGrid = {
    dimensions: [nx, ny, nz],
    values,
    cell,
    origin: [0, 0, 0],
    min,
    max,
    average: sum / expected,
  };

  const structure: Structure = {
    atoms,
    bonds: [],
    cell,
    volume,
    isosurface: defaultIsosurface(volume),
  };
  structure.bonds = generateBonds(structure);
  return structure;
}
