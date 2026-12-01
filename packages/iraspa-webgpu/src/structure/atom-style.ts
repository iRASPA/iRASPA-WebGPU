import type { Structure } from "./structure";

/**
 * Which atoms a style applies to. All given criteria must match; an empty
 * (or missing) selection selects all atoms. Strings are compared without case.
 */
export interface AtomSelection {
  /** Atom indices (0-based, in file order) */
  indices?: number[];
  /** Element symbols, e.g. "O" or ["C", "N"] */
  elements?: string | string[];
  /** Residue names (PDB), e.g. "ALA" */
  resnames?: string | string[];
  /** Atom names / labels, e.g. "CA" */
  names?: string | string[];
}

/** Resolved display overrides; null removes an override, undefined leaves it. */
export interface ResolvedAtomStyle {
  color?: [number, number, number] | null;
  radius?: number | null;
  hidden?: boolean;
}

/**
 * Set display overrides on the selected atoms of all frames.
 * Returns the number of atoms selected in the first frame.
 */
export function applyAtomStyle(
  frames: Structure[],
  selection: AtomSelection | null | undefined,
  style: ResolvedAtomStyle,
): number {
  const lower = (v: string | string[] | undefined): Set<string> | null =>
    v === undefined
      ? null
      : new Set((Array.isArray(v) ? v : [v]).map((x) => String(x).toLowerCase()));
  const sel = selection ?? {};
  const indices = sel.indices ? new Set(sel.indices) : null;
  const elements = lower(sel.elements);
  const resnames = lower(sel.resnames);
  const names = lower(sel.names);
  if (style.radius !== undefined && style.radius !== null && !(style.radius > 0)) {
    throw new Error("setAtomStyle: the radius must be positive");
  }
  let selected = 0;
  frames.forEach((frame, f) => {
    frame.atoms.forEach((a, i) => {
      if (indices && !indices.has(i)) return;
      if (elements && !elements.has(a.element.toLowerCase())) return;
      if (resnames && !resnames.has((a.resName ?? "").toLowerCase())) return;
      if (names && !names.has((a.label ?? "").toLowerCase())) return;
      if (f === 0) selected++;
      if (style.color === null) delete a.color;
      else if (style.color !== undefined) {
        a.color = [style.color[0], style.color[1], style.color[2]];
      }
      if (style.radius === null) delete a.radius;
      else if (style.radius !== undefined) a.radius = style.radius;
      if (style.hidden !== undefined) {
        if (style.hidden) a.hidden = true;
        else delete a.hidden;
      }
    });
  });
  return selected;
}
