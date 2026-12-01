import type { Vec3 } from "../math/vec3";
import type { Atom, Structure, UnitCell } from "./structure";
import { cellFromLengthsAngles, generateBonds } from "./structure";
import { elementFromLabel } from "./elements";
import { shareBondsFromFirstFrame } from "./trajectory";

/**
 * Compact trajectory: the elements (and the cell) are given once, and the
 * positions of all frames as one base64-encoded little-endian array of
 * nFrames * nAtoms * 3 numbers (frame-major, x y z per atom).
 *
 * - encoding "f32": 32-bit floats, positions in Å.
 * - encoding "i16": unsigned 16-bit integers q; position = origin + q * scale
 *   (per axis). Half the size of "f32"; the resolution is range / 65535.
 */
export interface BinaryTrajectorySpec {
  /** One element symbol per atom. */
  elements: string[];
  /** Base64 of the position array. */
  positions: string;
  /** Number of frames (default: derived from the length of the array). */
  frames?: number;
  encoding?: "f32" | "i16";
  /** For "i16": position = origin + q * scale. */
  origin?: [number, number, number];
  scale?: [number, number, number];
  /**
   * Optional cell (a, b, c, alpha, beta, gamma): one for all frames, or one
   * per frame (e.g. NPT). With a cell per frame, bonds are generated per frame.
   */
  cell?: number[] | number[][];
  /** Optional atom labels. */
  labels?: string[];
  /** Optional residue names (for selections). */
  resnames?: string[];
  /** Compute bonds from the first frame and share them (default true). */
  bonds?: boolean;
}

function base64ToBytes(text: string): Uint8Array {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/** Decode a compact trajectory into one Structure per frame. */
export function decodeBinaryTrajectory(spec: BinaryTrajectorySpec): Structure[] {
  const nAtoms = spec.elements.length;
  if (nAtoms === 0) throw new Error("Binary trajectory: no atoms");
  const encoding = spec.encoding ?? "f32";
  if (encoding !== "f32" && encoding !== "i16") {
    throw new Error(`Binary trajectory: unknown encoding ${String(encoding)}`);
  }
  const bytes = base64ToBytes(spec.positions);
  const itemSize = encoding === "f32" ? 4 : 2;
  const perFrame = nAtoms * 3 * itemSize;
  if (bytes.length === 0 || bytes.length % perFrame !== 0) {
    throw new Error(
      `Binary trajectory: ${bytes.length} bytes is not a multiple of ${perFrame} (${nAtoms} atoms, ${encoding})`,
    );
  }
  const nFrames = bytes.length / perFrame;
  if (spec.frames !== undefined && spec.frames !== nFrames) {
    throw new Error(`Binary trajectory: expected ${spec.frames} frames, got ${nFrames}`);
  }
  if (spec.labels && spec.labels.length !== nAtoms) {
    throw new Error("Binary trajectory: labels and elements differ in length");
  }
  if (encoding === "i16" && (!spec.origin || !spec.scale)) {
    throw new Error('Binary trajectory: encoding "i16" needs origin and scale');
  }

  const elements = spec.elements.map((e) => elementFromLabel(e).symbol);
  const origin = spec.origin ?? [0, 0, 0];
  const scale = spec.scale ?? [1, 1, 1];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (spec.resnames && spec.resnames.length !== nAtoms) {
    throw new Error("Binary trajectory: resnames and elements differ in length");
  }
  const toCell = (values: number[]): UnitCell => {
    if (values.length !== 6 || !values.every(Number.isFinite)) {
      throw new Error("Binary trajectory: a cell needs 6 numbers (a, b, c, alpha, beta, gamma)");
    }
    return cellFromLengthsAngles(values[0], values[1], values[2], values[3], values[4], values[5]);
  };
  let cells: (UnitCell | undefined)[] = new Array(nFrames).fill(undefined);
  let cellPerFrame = false;
  if (spec.cell && spec.cell.length > 0) {
    if (Array.isArray(spec.cell[0])) {
      const list = spec.cell as number[][];
      if (list.length !== nFrames) {
        throw new Error(`Binary trajectory: ${list.length} cells for ${nFrames} frames`);
      }
      cells = list.map(toCell);
      cellPerFrame = true;
    } else {
      const one = toCell(spec.cell as number[]);
      cells = cells.map(() => one);
    }
  }

  const frames: Structure[] = [];
  let offset = 0;
  for (let f = 0; f < nFrames; f++) {
    const atoms: Atom[] = new Array(nAtoms);
    for (let i = 0; i < nAtoms; i++) {
      const position: Vec3 = [0, 0, 0];
      for (let d = 0; d < 3; d++) {
        if (encoding === "f32") {
          position[d] = view.getFloat32(offset, true);
        } else {
          position[d] = origin[d] + view.getUint16(offset, true) * scale[d];
        }
        offset += itemSize;
      }
      const atom: Atom = { element: elements[i], position };
      if (spec.labels) atom.label = spec.labels[i];
      if (spec.resnames) atom.resName = spec.resnames[i];
      atoms[i] = atom;
    }
    frames.push({ atoms, bonds: [], cell: cells[f] });
  }
  if (spec.bonds ?? true) {
    if (cellPerFrame) {
      // The periodic images of a bond depend on the cell: generate the bonds for every frame
      for (const frame of frames) frame.bonds = generateBonds(frame);
    } else {
      frames[0].bonds = generateBonds(frames[0]);
      shareBondsFromFirstFrame(frames);
    }
  }
  return frames;
}
