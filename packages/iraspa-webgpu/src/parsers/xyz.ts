import type { Structure } from "../structure/structure";
import { generateBonds } from "../structure/structure";
import { elementFromLabel } from "../structure/elements";
import { shareBondsFromFirstFrame } from "../structure/trajectory";

function parseOneXYZBlock(
  lines: string[],
  start: number,
): { structure: Structure; next: number } | null {
  let idx = start;
  while (idx < lines.length && !lines[idx].trim()) idx++;
  if (idx >= lines.length) return null;

  const n = parseInt(lines[idx].trim(), 10);
  if (!Number.isFinite(n) || n < 0) {
    return null;
  }
  idx += 1;
  if (idx < lines.length) idx += 1;

  const atoms = [];
  for (let i = 0; i < n && idx < lines.length; i++, idx++) {
    const parts = lines[idx].trim().split(/\s+/);
    if (parts.length < 4) continue;
    const el = elementFromLabel(parts[0]);
    atoms.push({
      element: el.symbol,
      position: [
        parseFloat(parts[1]),
        parseFloat(parts[2]),
        parseFloat(parts[3]),
      ] as [number, number, number],
      label: parts[0],
    });
  }

  const structure: Structure = { atoms, bonds: [] };
  // Bonds only for the first frame; later frames share via shareBondsFromFirstFrame
  return { structure, next: idx };
}

/** Parse a single-frame XYZ (first block only). */
export function parseXYZ(text: string): Structure {
  const frames = parseXYZTrajectory(text);
  if (frames.length === 0) throw new Error("Empty XYZ file");
  return frames[0];
}

/**
 * Parse concatenated XYZ blocks (MD trajectory).
 * Each block: atom count, comment, N atom lines.
 * Bonds are computed once on frame 0 and shared when atom counts match.
 */
export function parseXYZTrajectory(text: string): Structure[] {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const frames: Structure[] = [];
  let idx = 0;
  while (idx < lines.length) {
    const block = parseOneXYZBlock(lines, idx);
    if (!block) break;
    if (block.structure.atoms.length === 0 && block.next === idx) break;
    frames.push(block.structure);
    idx = block.next;
  }
  if (frames.length === 0) throw new Error("No XYZ frames found");
  frames[0].bonds = generateBonds(frames[0]);
  return shareBondsFromFirstFrame(frames);
}
