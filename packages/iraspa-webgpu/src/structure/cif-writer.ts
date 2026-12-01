import type { Structure, UnitCell } from "./structure";
import { cartesianToFractional, cellLengthsAngles } from "./structure";

function fmt(n: number, digits = 6): string {
  return n.toFixed(digits);
}

/**
 * Write a P1 CIF with fractional atom sites (Å cell).
 * Cartesian atom positions are converted via the structure's unit cell.
 */
export function structureToCIF(
  structure: Structure,
  dataName = "iRASPA_WebGL",
): string {
  if (!structure.cell) {
    throw new Error("CIF export requires a unit cell");
  }
  const cell = structure.cell;
  const { a, b, c, alpha, beta, gamma } = cellLengthsAngles(cell);
  const safeName = dataName.replace(/\s+/g, "_").replace(/[^\w.-]/g, "") || "structure";

  const lines: string[] = [
    `data_${safeName}`,
    `_cell_length_a    ${fmt(a, 4)}`,
    `_cell_length_b    ${fmt(b, 4)}`,
    `_cell_length_c    ${fmt(c, 4)}`,
    `_cell_angle_alpha ${fmt(alpha, 2)}`,
    `_cell_angle_beta  ${fmt(beta, 2)}`,
    `_cell_angle_gamma ${fmt(gamma, 2)}`,
    "",
    "loop_",
    "_symmetry_equiv_pos_as_xyz",
    "'x, y, z'",
    "",
    "loop_",
    "_atom_site_label",
    "_atom_site_type_symbol",
    "_atom_site_fract_x",
    "_atom_site_fract_y",
    "_atom_site_fract_z",
  ];

  const used = new Map<string, number>();
  for (const atom of structure.atoms) {
    const f = cartesianToFractional(cell, atom.position);
    const el = atom.element;
    const n = (used.get(el) ?? 0) + 1;
    used.set(el, n);
    const label = atom.label?.trim() || `${el}${n}`;
    lines.push(
      `${pad(label, 6)} ${pad(el, 2)} ${fmt(f[0])} ${fmt(f[1])} ${fmt(f[2])}`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

function pad(s: string, w: number): string {
  return s.length >= w ? s : s.padEnd(w);
}

export type { UnitCell };
