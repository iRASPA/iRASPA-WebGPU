import type { Vec3 } from "../math/vec3";
import { add, scale } from "../math/vec3";
import type { Structure } from "./structure";
import { generateBonds } from "./structure";

export interface TrajectoryOptions {
  /** Number of frames (default 24) */
  frames?: number;
  /** Max displacement in Å (default 0.35) */
  amplitude?: number;
  /** World-space oscillation axis (default [0,1,0]) */
  axis?: Vec3;
  /** If true, regenerate bonds each frame (default false — copy from base) */
  rebond?: boolean;
}

/**
 * If all frames have the same atom count, copy bonds from the first frame
 * onto later frames (typical MD: topology fixed, positions change).
 */
export function shareBondsFromFirstFrame(frames: Structure[]): Structure[] {
  if (frames.length <= 1) return frames;
  const base = frames[0];
  const n = base.atoms.length;
  const bonds = base.bonds;
  for (let i = 1; i < frames.length; i++) {
    if (frames[i].atoms.length !== n) continue;
    if (frames[i].bonds.length === bonds.length && bonds.length > 0) continue;
    frames[i].bonds = bonds.map((b) =>
      b.imageOffset
        ? { i: b.i, j: b.j, imageOffset: [...b.imageOffset] as Vec3 }
        : { i: b.i, j: b.j },
    );
  }
  return frames;
}

/**
 * Build a simple oscillating trajectory from a structure (demo / morph).
 * Atoms move along `axis` with a sine phase that varies by atom index.
 */
export function makeOscillatingTrajectory(
  base: Structure,
  options: TrajectoryOptions = {},
): Structure[] {
  const n = Math.max(2, Math.floor(options.frames ?? 24));
  const amp = options.amplitude ?? 0.35;
  const axis = options.axis ?? ([0, 1, 0] as Vec3);
  const axisLen = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const dir: Vec3 = [axis[0] / axisLen, axis[1] / axisLen, axis[2] / axisLen];
  const rebond = options.rebond ?? false;

  const out: Structure[] = [];
  for (let f = 0; f < n; f++) {
    const phase0 = (2 * Math.PI * f) / n;
    const atoms = base.atoms.map((a, i) => {
      const phase = phase0 + ((i * 0.35) % (2 * Math.PI));
      const disp = amp * Math.sin(phase);
      return {
        ...a,
        position: add(a.position, scale(dir, disp)) as Vec3,
      };
    });
    const frame: Structure = {
      atoms,
      bonds: [],
      cell: base.cell
        ? { a: [...base.cell.a], b: [...base.cell.b], c: [...base.cell.c] }
        : undefined,
    };
    frame.bonds = rebond
      ? generateBonds(frame)
      : base.bonds.map((b) => ({ ...b }));
    out.push(frame);
  }
  return out;
}
