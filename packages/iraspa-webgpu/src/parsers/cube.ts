import type { Vec3 } from "../math/vec3";
import { elementFromAtomicNumber } from "../structure/elements";
import type { Structure, UnitCell } from "../structure/structure";
import {
  cartesianToFractional,
  defaultIsosurface,
  fractionalToCartesian,
  generateBonds,
} from "../structure/structure";

const BOHR_TO_ANGSTROM = 0.529177249;

/**
 * Gaussian CUBE (iRASPA SKGaussianCubeParser).
 * Voxel counts &lt; 0 ⇒ lengths already in Å; otherwise Bohr → Å.
 * Density layout: index = x + nx*y + nx*ny*z (file: x outer, z inner).
 */
export function parseCUBE(text: string): Structure {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  if (lines.length < 6) throw new Error("CUBE file too short");

  let li = 2; // skip two comment lines
  const header = lines[li++].trim().split(/\s+/).filter(Boolean);
  if (header.length < 1) throw new Error("CUBE missing atom count / origin");
  const numberOfAtoms = parseInt(header[0], 10);
  const origin: Vec3 = [
    header.length >= 4 ? parseFloat(header[1]) : 0,
    header.length >= 4 ? parseFloat(header[2]) : 0,
    header.length >= 4 ? parseFloat(header[3]) : 0,
  ];

  const readAxis = (): { n: number; factor: number; v: Vec3 } => {
    const p = lines[li++].trim().split(/\s+/).filter(Boolean);
    if (p.length < 4) throw new Error("CUBE missing voxel axis");
    const nRaw = parseFloat(p[0]);
    const n = Math.abs(Math.trunc(nRaw));
    const factor = nRaw < 0 ? 1 : BOHR_TO_ANGSTROM;
    return {
      n,
      factor,
      v: [parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])],
    };
  };

  const ax = readAxis();
  const ay = readAxis();
  const az = readAxis();
  const nx = ax.n;
  const ny = ay.n;
  const nz = az.n;

  const cell: UnitCell = {
    a: [
      ax.factor * nx * ax.v[0],
      ax.factor * nx * ax.v[1],
      ax.factor * nx * ax.v[2],
    ],
    b: [
      ay.factor * ny * ay.v[0],
      ay.factor * ny * ay.v[1],
      ay.factor * ny * ay.v[2],
    ],
    c: [
      az.factor * nz * az.v[0],
      az.factor * nz * az.v[1],
      az.factor * nz * az.v[2],
    ],
  };

  const originA: Vec3 = [
    ax.factor * origin[0],
    ay.factor * origin[1],
    az.factor * origin[2],
  ];

  const atoms = [];
  for (let i = 0; i < Math.abs(numberOfAtoms); i++) {
    const p = lines[li++].trim().split(/\s+/).filter(Boolean);
    if (p.length < 5) throw new Error("CUBE missing atom line");
    const z = parseInt(p[0], 10);
    const el = elementFromAtomicNumber(z);
    const posA: Vec3 = [
      ax.factor * parseFloat(p[2]) - originA[0],
      ay.factor * parseFloat(p[3]) - originA[1],
      az.factor * parseFloat(p[4]) - originA[2],
    ];
    const frac = wrapFrac(cartesianToFractional(cell, posA));
    atoms.push({
      element: el.symbol,
      position: fractionalToCartesian(cell, frac),
      label: `${el.symbol}${i + 1}`,
    });
  }

  if (numberOfAtoms < 0) {
    li++;
  }

  const rest = lines.slice(li).join(" ");
  const nums = rest.trim().split(/\s+/).filter(Boolean);
  const expected = nx * ny * nz;
  if (nums.length < expected) {
    throw new Error(
      `CUBE density short: got ${nums.length}, expected ${expected}`,
    );
  }

  const values = new Float32Array(expected);
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let t = 0;
  for (let x = 0; x < nx; x++) {
    for (let y = 0; y < ny; y++) {
      for (let z = 0; z < nz; z++) {
        const v = parseFloat(nums[t++]);
        const index = x + nx * y + nx * ny * z;
        values[index] = v;
        if (v < min) min = v;
        if (v > max) max = v;
        sum += v;
      }
    }
  }

  const volume = {
    dimensions: [nx, ny, nz] as [number, number, number],
    values,
    cell,
    origin: originA,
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

function wrapFrac(f: Vec3): Vec3 {
  return [
    f[0] - Math.floor(f[0]),
    f[1] - Math.floor(f[1]),
    f[2] - Math.floor(f[2]),
  ];
}
