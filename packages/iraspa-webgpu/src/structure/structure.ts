import type { Vec3 } from "../math/vec3";
import { add, distance } from "../math/vec3";
import { getElement } from "./elements";

export interface Atom {
  element: string;
  position: Vec3;
  /** Optional site label from CIF */
  label?: string;
  /** Residue name and number (PDB), for selections */
  resName?: string;
  resSeq?: number;
  /** Display overrides (Viewer.setAtomStyle): color (rgb 0..1), radius in Å, hidden */
  color?: [number, number, number];
  radius?: number;
  hidden?: boolean;
  /**
   * Selective-dynamics flags (POSCAR): true along a lattice vector holds the
   * atom fixed in that direction ('F' in the file).
   */
  fixed?: [boolean, boolean, boolean];
}

export interface Bond {
  i: number;
  j: number;
  /** Cartesian offset added to atom j when drawing (minimum-image / PBC) */
  imageOffset?: Vec3;
}

export interface UnitCell {
  /** Lattice vectors as columns: a, b, c */
  a: Vec3;
  b: Vec3;
  c: Vec3;
}

/**
 * iRASPA-QT SKCell minimum/maximum replicas (inclusive).
 * Default (0,0,0)–(0,0,0) = single cell. Display-only — does not bake a supercell.
 */
export interface ReplicaRange {
  min: [number, number, number];
  max: [number, number, number];
}

/** Scalar field on a regular grid (CUBE / CHGCAR). Index: x + nx*y + nx*ny*z. */
export interface VolumeGrid {
  dimensions: [number, number, number];
  values: Float32Array;
  cell: UnitCell;
  /** Grid origin in Å (CUBE); typically [0,0,0] for CHGCAR. */
  origin: Vec3;
  min: number;
  max: number;
  average: number;
}

/** iRASPA energy/isosurface display settings. */
export interface IsosurfaceSpec {
  visible: boolean;
  isolevel: number;
  /** 1 = opaque path; ≤ ~0.99999 → dual-cull transparent. */
  opacity: number;
  colorFront: [number, number, number];
  colorBack: [number, number, number];
}

export interface Structure {
  atoms: Atom[];
  bonds: Bond[];
  cell?: UnitCell;
  /** View replicas (iRASPA-QT). Omitted ⇒ single cell. */
  replicas?: ReplicaRange;
  volume?: VolumeGrid;
  isosurface?: IsosurfaceSpec;
}

export function defaultIsosurface(volume: VolumeGrid): IsosurfaceSpec {
  return {
    visible: true,
    isolevel: volume.average,
    opacity: 1,
    colorFront: [1, 1, 1],
    colorBack: [1, 1, 1],
  };
}

/** Scalar triple product |a·(b×c)| — cell volume in Å³. */
export function cellVolume(cell: UnitCell): number {
  const [ax, ay, az] = cell.a;
  const [bx, by, bz] = cell.b;
  const [cx, cy, cz] = cell.c;
  return Math.abs(
    ax * (by * cz - bz * cy) -
      ay * (bx * cz - bz * cx) +
      az * (bx * cy - by * cx),
  );
}

export function cellFromLengthsAngles(
  a: number,
  b: number,
  c: number,
  alphaDeg: number,
  betaDeg: number,
  gammaDeg: number,
): UnitCell {
  const alpha = (alphaDeg * Math.PI) / 180;
  const beta = (betaDeg * Math.PI) / 180;
  const gamma = (gammaDeg * Math.PI) / 180;
  // double3x3::fromCellParameters: the cosine as sin(π/2 − angle) and the sine
  // as cos(π/2 − angle), which are exactly 0 and 1 for a right angle
  // (Math.cos(π/2) is 6e-17, which tilted the b and c axes of every
  // orthogonal cell by that much)
  const cosA = Math.sin(0.5 * Math.PI - alpha);
  const cosB = Math.sin(0.5 * Math.PI - beta);
  const cosG = Math.sin(0.5 * Math.PI - gamma);
  const sinG = Math.cos(0.5 * Math.PI - gamma);

  const temp = (cosA - cosG * cosB) / sinG;
  const vA: Vec3 = [a, 0, 0];
  const vB: Vec3 = [b * cosG, b * sinG, 0];
  const vC: Vec3 = [
    c * cosB,
    c * temp,
    c * Math.sqrt(Math.max(0, 1 - cosB * cosB - temp * temp)),
  ];
  return { a: vA, b: vB, c: vC };
}

export function fractionalToCartesian(cell: UnitCell, f: Vec3): Vec3 {
  return [
    cell.a[0] * f[0] + cell.b[0] * f[1] + cell.c[0] * f[2],
    cell.a[1] * f[0] + cell.b[1] * f[1] + cell.c[1] * f[2],
    cell.a[2] * f[0] + cell.b[2] * f[1] + cell.c[2] * f[2],
  ];
}

/** Inverse of fractionalToCartesian (cartesian Å → fractional). */
export function cartesianToFractional(cell: UnitCell, p: Vec3): Vec3 {
  const m = [
    cell.a[0],
    cell.b[0],
    cell.c[0],
    cell.a[1],
    cell.b[1],
    cell.c[1],
    cell.a[2],
    cell.b[2],
    cell.c[2],
  ];
  const det =
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6]);
  if (Math.abs(det) < 1e-18) return [0, 0, 0];
  const invDet = 1 / det;
  const inv = [
    (m[4] * m[8] - m[5] * m[7]) * invDet,
    (m[2] * m[7] - m[1] * m[8]) * invDet,
    (m[1] * m[5] - m[2] * m[4]) * invDet,
    (m[5] * m[6] - m[3] * m[8]) * invDet,
    (m[0] * m[8] - m[2] * m[6]) * invDet,
    (m[2] * m[3] - m[0] * m[5]) * invDet,
    (m[3] * m[7] - m[4] * m[6]) * invDet,
    (m[1] * m[6] - m[0] * m[7]) * invDet,
    (m[0] * m[4] - m[1] * m[3]) * invDet,
  ];
  return [
    inv[0] * p[0] + inv[1] * p[1] + inv[2] * p[2],
    inv[3] * p[0] + inv[4] * p[1] + inv[5] * p[2],
    inv[6] * p[0] + inv[7] * p[1] + inv[8] * p[2],
  ];
}

export function cellLengthsAngles(cell: UnitCell): {
  a: number;
  b: number;
  c: number;
  alpha: number;
  beta: number;
  gamma: number;
} {
  const len = (v: Vec3) => Math.hypot(v[0], v[1], v[2]);
  const a = len(cell.a);
  const b = len(cell.b);
  const c = len(cell.c);
  const ang = (u: Vec3, v: Vec3) => {
    const d = Math.hypot(u[0], u[1], u[2]) * Math.hypot(v[0], v[1], v[2]);
    if (d < 1e-18) return 90;
    const cos = Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / d));
    return (Math.acos(cos) * 180) / Math.PI;
  };
  return {
    a,
    b,
    c,
    alpha: ang(cell.b, cell.c),
    beta: ang(cell.a, cell.c),
    gamma: ang(cell.a, cell.b),
  };
}

function latticeOffset(cell: UnitCell, i: number, j: number, k: number): Vec3 {
  return [
    cell.a[0] * i + cell.b[0] * j + cell.c[0] * k,
    cell.a[1] * i + cell.b[1] * j + cell.c[1] * k,
    cell.a[2] * i + cell.b[2] * j + cell.c[2] * k,
  ];
}

/**
 * Distance-based bonds. With a unit cell, uses minimum-image search over
 * neighbouring cells (±1) so bonds across periodic faces are found.
 */
export function generateBonds(structure: Structure, tolerance = 0.45): Bond[] {
  const atoms = structure.atoms;
  const bonds: Bond[] = [];
  const n = atoms.length;
  const cell = structure.cell;
  const images: Vec3[] = [[0, 0, 0]];
  if (cell) {
    for (let di = -1; di <= 1; di++) {
      for (let dj = -1; dj <= 1; dj++) {
        for (let dk = -1; dk <= 1; dk++) {
          if (di === 0 && dj === 0 && dk === 0) continue;
          images.push(latticeOffset(cell, di, dj, dk));
        }
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const ei = getElement(atoms[i].element);
    for (let j = i + 1; j < n; j++) {
      const ej = getElement(atoms[j].element);
      const cutoff = ei.covalent + ej.covalent + tolerance;
      let bestD = Infinity;
      let bestOffset: Vec3 | undefined;
      for (const off of images) {
        const pj = add(atoms[j].position, off);
        const d = distance(atoms[i].position, pj);
        if (d < bestD) {
          bestD = d;
          bestOffset = off[0] === 0 && off[1] === 0 && off[2] === 0 ? undefined : off;
        }
      }
      if (bestD > 0.4 && bestD < cutoff) {
        const bond: Bond = { i, j };
        if (bestOffset) bond.imageOffset = bestOffset;
        bonds.push(bond);
      }
    }
  }
  return bonds;
}

export function unitCellCorners(cell: UnitCell): Vec3[] {
  const o: Vec3 = [0, 0, 0];
  const a = cell.a;
  const b = cell.b;
  const c = cell.c;
  return [
    o,
    a,
    b,
    c,
    add(a, b),
    add(a, c),
    add(b, c),
    add(add(a, b), c),
  ];
}

export function defaultReplicaRange(): ReplicaRange {
  return { min: [0, 0, 0], max: [0, 0, 0] };
}

/** Ensure min≤max per axis (truncated integers). */
export function normalizeReplicaRange(
  range?: ReplicaRange | null,
): ReplicaRange {
  if (!range) return defaultReplicaRange();
  const axis = (a: number, b: number): [number, number] => {
    const lo = Math.trunc(Math.min(a, b));
    const hi = Math.trunc(Math.max(a, b));
    return [lo, hi];
  };
  const [minX, maxX] = axis(range.min[0], range.max[0]);
  const [minY, maxY] = axis(range.min[1], range.max[1]);
  const [minZ, maxZ] = axis(range.min[2], range.max[2]);
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

/** Counts along a,b,c for an inclusive replica range. */
export function replicaCounts(
  range?: ReplicaRange | null,
): [number, number, number] {
  const r = normalizeReplicaRange(range);
  return [
    r.max[0] - r.min[0] + 1,
    r.max[1] - r.min[1] + 1,
    r.max[2] - r.min[2] + 1,
  ];
}

/** Cartesian offset = i·a + j·b + k·c */
export function latticeTranslation(
  cell: UnitCell,
  i: number,
  j: number,
  k: number,
): Vec3 {
  return [
    cell.a[0] * i + cell.b[0] * j + cell.c[0] * k,
    cell.a[1] * i + cell.b[1] * j + cell.c[1] * k,
    cell.a[2] * i + cell.b[2] * j + cell.c[2] * k,
  ];
}

/** Inclusive replica indices (iRASPA Crystal::renderAtoms loops). */
export function* iterReplicaIndices(
  range?: ReplicaRange | null,
): Generator<[number, number, number]> {
  const r = normalizeReplicaRange(range);
  for (let i = r.min[0]; i <= r.max[0]; i++) {
    for (let j = r.min[1]; j <= r.max[1]; j++) {
      for (let k = r.min[2]; k <= r.max[2]; k++) {
        yield [i, j, k];
      }
    }
  }
}

/**
 * Unit-cell wireframe over replicas (iRASPA renderUnitCell*):
 * lattice points k ∈ [min, max+1], edges when still inside max.
 */
export function unitCellReplicaFrame(
  cell: UnitCell,
  range?: ReplicaRange | null,
): { corners: Vec3[]; edges: [Vec3, Vec3][] } {
  const r = normalizeReplicaRange(range);
  const corners: Vec3[] = [];
  const cornerKey = new Map<string, number>();
  const keyOf = (i: number, j: number, k: number) => `${i},${j},${k}`;
  const addCorner = (i: number, j: number, k: number): number => {
    const key = keyOf(i, j, k);
    const existing = cornerKey.get(key);
    if (existing != null) return existing;
    const idx = corners.length;
    corners.push(latticeTranslation(cell, i, j, k));
    cornerKey.set(key, idx);
    return idx;
  };
  const edges: [Vec3, Vec3][] = [];
  for (let i = r.min[0]; i <= r.max[0] + 1; i++) {
    for (let j = r.min[1]; j <= r.max[1] + 1; j++) {
      for (let k = r.min[2]; k <= r.max[2] + 1; k++) {
        const c0 = addCorner(i, j, k);
        if (i <= r.max[0]) {
          edges.push([corners[c0], corners[addCorner(i + 1, j, k)]]);
        }
        if (j <= r.max[1]) {
          edges.push([corners[c0], corners[addCorner(i, j + 1, k)]]);
        }
        if (k <= r.max[2]) {
          edges.push([corners[c0], corners[addCorner(i, j, k + 1)]]);
        }
      }
    }
  }
  return { corners, edges };
}

/**
 * iRASPA-QT Crystal::renderUnitCell* radius:
 * `0.0025 * max(AABB widths) * unitCellScaleFactor`
 */
export function unitCellFrameRadius(
  cell: UnitCell,
  scaleFactor = 1,
): number {
  const corners = unitCellCorners(cell);
  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;
  for (const p of corners) {
    minX = Math.min(minX, p[0]);
    minY = Math.min(minY, p[1]);
    minZ = Math.min(minZ, p[2]);
    maxX = Math.max(maxX, p[0]);
    maxY = Math.max(maxY, p[1]);
    maxZ = Math.max(maxZ, p[2]);
  }
  const maxWidth = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
  return 0.0025 * Math.max(maxWidth, 1e-6) * scaleFactor;
}

/** 12 edges as pairs of corner indices */
export const UNIT_CELL_EDGES: [number, number][] = [
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 4],
  [1, 5],
  [2, 4],
  [2, 6],
  [3, 5],
  [3, 6],
  [4, 7],
  [5, 7],
  [6, 7],
];

/** Build an n×m×p supercell (replicates atoms; expands lattice). */
export function makeSupercell(
  structure: Structure,
  nx: number,
  ny: number,
  nz: number,
): Structure {
  const ix = Math.max(1, Math.floor(nx));
  const iy = Math.max(1, Math.floor(ny));
  const iz = Math.max(1, Math.floor(nz));
  if (!structure.cell) {
    throw new Error("Supercell requires a unit cell (CIF/POSCAR/CRYST1)");
  }
  const { a, b, c } = structure.cell;
  const atoms: Atom[] = [];
  for (let i = 0; i < ix; i++) {
    for (let j = 0; j < iy; j++) {
      for (let k = 0; k < iz; k++) {
        const offset: Vec3 = [
          a[0] * i + b[0] * j + c[0] * k,
          a[1] * i + b[1] * j + c[1] * k,
          a[2] * i + b[2] * j + c[2] * k,
        ];
        for (const atom of structure.atoms) {
          atoms.push({
            ...atom,
            position: add(atom.position, offset),
          });
        }
      }
    }
  }
  const cell: UnitCell = {
    a: [a[0] * ix, a[1] * ix, a[2] * ix],
    b: [b[0] * iy, b[1] * iy, b[2] * iy],
    c: [c[0] * iz, c[1] * iz, c[2] * iz],
  };
  const out: Structure = { atoms, bonds: [], cell };
  out.bonds = generateBonds(out);
  return out;
}

export function bondEndpointJ(structure: Structure, bond: Bond): Vec3 {
  const base = structure.atoms[bond.j].position;
  return bond.imageOffset ? add(base, bond.imageOffset) : base;
}
