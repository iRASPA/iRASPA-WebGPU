import type { Structure } from "../structure/structure";
import {
  cellFromLengthsAngles,
  generateBonds,
} from "../structure/structure";
import { elementFromLabel } from "../structure/elements";
import type { Vec3 } from "../math/vec3";
import { shareBondsFromFirstFrame } from "../structure/trajectory";

interface PdbAtom {
  element: string;
  position: Vec3;
  label: string;
  resName?: string;
  resSeq?: number;
}

function parseCryst1(raw: string): Structure["cell"] | undefined {
  if (!raw.startsWith("CRYST1") || raw.length < 54) return undefined;
  const a = parseFloat(raw.slice(6, 15));
  const b = parseFloat(raw.slice(15, 24));
  const c = parseFloat(raw.slice(24, 33));
  const alpha = parseFloat(raw.slice(33, 40));
  const beta = parseFloat(raw.slice(40, 47));
  const gamma = parseFloat(raw.slice(47, 54));
  if (![a, b, c, alpha, beta, gamma].every(Number.isFinite)) return undefined;
  return cellFromLengthsAngles(a, b, c, alpha, beta, gamma);
}

function parseAtomRecord(raw: string): PdbAtom | null {
  if (!(raw.startsWith("ATOM") || raw.startsWith("HETATM"))) return null;
  if (raw.length < 54) return null;

  const x = parseFloat(raw.slice(30, 38));
  const y = parseFloat(raw.slice(38, 46));
  const z = parseFloat(raw.slice(46, 54));
  if (![x, y, z].every(Number.isFinite)) return null;

  let element = "";
  if (raw.length >= 78) {
    element = raw.slice(76, 78).trim();
  }
  if (!element) {
    const name = raw.slice(12, 16).trim();
    element = elementFromLabel(name).symbol;
  } else {
    element = elementFromLabel(element).symbol;
  }

  const atom: PdbAtom = {
    element,
    position: [x, y, z],
    label: raw.slice(12, 16).trim(),
  };
  const resName = raw.slice(17, 20).trim();
  if (resName) atom.resName = resName;
  const resSeq = parseInt(raw.slice(22, 26), 10);
  if (Number.isFinite(resSeq)) atom.resSeq = resSeq;
  return atom;
}

function finishModel(
  atoms: PdbAtom[],
  cell: Structure["cell"],
  computeBonds: boolean,
): Structure | null {
  if (atoms.length === 0) return null;
  const structure: Structure = {
    atoms: atoms.map((a) => ({ ...a })),
    bonds: [],
    cell,
  };
  if (computeBonds) structure.bonds = generateBonds(structure);
  return structure;
}

/**
 * Minimal PDB parser: ATOM / HETATM records (cartesian Å).
 * CRYST1 sets an optional cell when present.
 * Multi-model files: returns the first MODEL (or all atoms if no MODEL cards).
 */
export function parsePDB(text: string): Structure {
  const frames = parsePDBTrajectory(text);
  if (frames.length === 0) throw new Error("No ATOM/HETATM records in PDB");
  return frames[0];
}

/**
 * Parse PDB with MODEL/ENDMDL as a trajectory.
 * Files without MODEL cards yield a single frame.
 * Bonds are computed on frame 0 and shared when atom counts match.
 */
export function parsePDBTrajectory(text: string): Structure[] {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const frames: Structure[] = [];
  let cell: Structure["cell"];
  let atoms: PdbAtom[] = [];
  let inModel = false;
  let sawModel = false;

  const flush = (computeBonds: boolean) => {
    const s = finishModel(atoms, cell, computeBonds);
    if (s) frames.push(s);
    atoms = [];
  };

  for (const raw of lines) {
    const cryst = parseCryst1(raw);
    if (cryst) {
      cell = cryst;
      continue;
    }

    if (raw.startsWith("MODEL")) {
      sawModel = true;
      if (inModel && atoms.length > 0) flush(frames.length === 0);
      inModel = true;
      atoms = [];
      continue;
    }

    if (raw.startsWith("ENDMDL")) {
      if (inModel) {
        flush(frames.length === 0);
        inModel = false;
      }
      continue;
    }

    const atom = parseAtomRecord(raw);
    if (atom) atoms.push(atom);
  }

  // Trailing atoms (no ENDMDL, or no MODEL cards)
  if (atoms.length > 0) {
    flush(frames.length === 0);
  }

  if (frames.length === 0) throw new Error("No ATOM/HETATM records in PDB");

  if (!sawModel && frames.length === 1 && frames[0].bonds.length === 0) {
    frames[0].bonds = generateBonds(frames[0]);
  } else if (frames[0].bonds.length === 0) {
    frames[0].bonds = generateBonds(frames[0]);
  }

  return shareBondsFromFirstFrame(frames);
}
