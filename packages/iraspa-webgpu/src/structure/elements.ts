export interface ElementData {
  symbol: string;
  atomicNumber: number;
  /** Covalent radius (Å) */
  covalent: number;
  /** VDW radius (Å) */
  vdw: number;
  /** RGB 0..1 */
  color: [number, number, number];
}

const TABLE: Record<string, ElementData> = {
  H: { symbol: "H", atomicNumber: 1, covalent: 0.31, vdw: 1.2, color: [1, 1, 1] },
  He: { symbol: "He", atomicNumber: 2, covalent: 0.28, vdw: 1.4, color: [0.85, 1, 1] },
  Li: { symbol: "Li", atomicNumber: 3, covalent: 1.28, vdw: 1.82, color: [0.8, 0.5, 1] },
  Be: { symbol: "Be", atomicNumber: 4, covalent: 0.96, vdw: 1.53, color: [0.76, 1, 0] },
  B: { symbol: "B", atomicNumber: 5, covalent: 0.84, vdw: 1.92, color: [1, 0.71, 0.71] },
  C: { symbol: "C", atomicNumber: 6, covalent: 0.76, vdw: 1.7, color: [0.3, 0.3, 0.3] },
  N: { symbol: "N", atomicNumber: 7, covalent: 0.71, vdw: 1.55, color: [0.19, 0.31, 0.97] },
  O: { symbol: "O", atomicNumber: 8, covalent: 0.66, vdw: 1.52, color: [1, 0.05, 0.05] },
  F: { symbol: "F", atomicNumber: 9, covalent: 0.57, vdw: 1.47, color: [0.56, 0.88, 0.31] },
  Ne: { symbol: "Ne", atomicNumber: 10, covalent: 0.58, vdw: 1.54, color: [0.7, 0.89, 0.96] },
  Na: { symbol: "Na", atomicNumber: 11, covalent: 1.66, vdw: 2.27, color: [0.67, 0.36, 0.95] },
  Mg: { symbol: "Mg", atomicNumber: 12, covalent: 1.41, vdw: 1.73, color: [0.54, 1, 0] },
  Al: { symbol: "Al", atomicNumber: 13, covalent: 1.21, vdw: 1.84, color: [0.75, 0.65, 0.65] },
  Si: { symbol: "Si", atomicNumber: 14, covalent: 1.11, vdw: 2.1, color: [0.94, 0.78, 0.63] },
  P: { symbol: "P", atomicNumber: 15, covalent: 1.07, vdw: 1.8, color: [1, 0.5, 0] },
  S: { symbol: "S", atomicNumber: 16, covalent: 1.05, vdw: 1.8, color: [1, 1, 0.19] },
  Cl: { symbol: "Cl", atomicNumber: 17, covalent: 1.02, vdw: 1.75, color: [0.12, 0.94, 0.12] },
  Ar: { symbol: "Ar", atomicNumber: 18, covalent: 1.06, vdw: 1.88, color: [0.5, 0.82, 0.89] },
  K: { symbol: "K", atomicNumber: 19, covalent: 2.03, vdw: 2.75, color: [0.56, 0.25, 0.83] },
  Ca: { symbol: "Ca", atomicNumber: 20, covalent: 1.76, vdw: 2.31, color: [0.24, 1, 0] },
  Ti: { symbol: "Ti", atomicNumber: 22, covalent: 1.6, vdw: 1.87, color: [0.75, 0.76, 0.78] },
  Cr: { symbol: "Cr", atomicNumber: 24, covalent: 1.39, vdw: 1.89, color: [0.54, 0.6, 0.78] },
  Mn: { symbol: "Mn", atomicNumber: 25, covalent: 1.39, vdw: 1.97, color: [0.61, 0.48, 0.78] },
  Fe: { symbol: "Fe", atomicNumber: 26, covalent: 1.32, vdw: 1.94, color: [0.88, 0.4, 0.2] },
  Co: { symbol: "Co", atomicNumber: 27, covalent: 1.26, vdw: 1.92, color: [0.94, 0.56, 0.63] },
  Ni: { symbol: "Ni", atomicNumber: 28, covalent: 1.24, vdw: 1.63, color: [0.31, 0.82, 0.31] },
  Cu: { symbol: "Cu", atomicNumber: 29, covalent: 1.32, vdw: 1.4, color: [0.78, 0.5, 0.2] },
  Zn: { symbol: "Zn", atomicNumber: 30, covalent: 1.22, vdw: 1.39, color: [0.49, 0.5, 0.69] },
  Ga: { symbol: "Ga", atomicNumber: 31, covalent: 1.22, vdw: 1.87, color: [0.76, 0.56, 0.56] },
  Ge: { symbol: "Ge", atomicNumber: 32, covalent: 1.2, vdw: 2.11, color: [0.4, 0.56, 0.56] },
  As: { symbol: "As", atomicNumber: 33, covalent: 1.19, vdw: 1.85, color: [0.74, 0.5, 0.89] },
  Se: { symbol: "Se", atomicNumber: 34, covalent: 1.2, vdw: 1.9, color: [1, 0.63, 0] },
  Br: { symbol: "Br", atomicNumber: 35, covalent: 1.2, vdw: 1.85, color: [0.65, 0.16, 0.16] },
  Kr: { symbol: "Kr", atomicNumber: 36, covalent: 1.16, vdw: 2.02, color: [0.36, 0.72, 0.82] },
  Rb: { symbol: "Rb", atomicNumber: 37, covalent: 2.2, vdw: 3.03, color: [0.44, 0.18, 0.69] },
  Sr: { symbol: "Sr", atomicNumber: 38, covalent: 1.95, vdw: 2.49, color: [0, 1, 0] },
  Zr: { symbol: "Zr", atomicNumber: 40, covalent: 1.75, vdw: 1.86, color: [0.58, 0.58, 0.65] },
  Mo: { symbol: "Mo", atomicNumber: 42, covalent: 1.54, vdw: 2.09, color: [0.33, 0.71, 0.71] },
  Ru: { symbol: "Ru", atomicNumber: 44, covalent: 1.46, vdw: 2.07, color: [0.14, 0.56, 0.56] },
  Rh: { symbol: "Rh", atomicNumber: 45, covalent: 1.42, vdw: 1.95, color: [0.04, 0.49, 0.55] },
  Pd: { symbol: "Pd", atomicNumber: 46, covalent: 1.39, vdw: 1.63, color: [0, 0.41, 0.52] },
  Ag: { symbol: "Ag", atomicNumber: 47, covalent: 1.45, vdw: 1.72, color: [0.75, 0.75, 0.75] },
  Cd: { symbol: "Cd", atomicNumber: 48, covalent: 1.44, vdw: 1.58, color: [1, 0.85, 0.56] },
  In: { symbol: "In", atomicNumber: 49, covalent: 1.42, vdw: 1.93, color: [0.65, 0.46, 0.45] },
  Sn: { symbol: "Sn", atomicNumber: 50, covalent: 1.39, vdw: 2.17, color: [0.4, 0.5, 0.5] },
  Sb: { symbol: "Sb", atomicNumber: 51, covalent: 1.39, vdw: 2.06, color: [0.62, 0.39, 0.71] },
  Te: { symbol: "Te", atomicNumber: 52, covalent: 1.38, vdw: 2.06, color: [0.83, 0.48, 0] },
  I: { symbol: "I", atomicNumber: 53, covalent: 1.39, vdw: 1.98, color: [0.58, 0, 0.58] },
  Xe: { symbol: "Xe", atomicNumber: 54, covalent: 1.4, vdw: 2.16, color: [0.26, 0.62, 0.69] },
  Cs: { symbol: "Cs", atomicNumber: 55, covalent: 2.44, vdw: 3.43, color: [0.34, 0.1, 0.56] },
  Ba: { symbol: "Ba", atomicNumber: 56, covalent: 2.15, vdw: 2.68, color: [0, 0.79, 0] },
  La: { symbol: "La", atomicNumber: 57, covalent: 2.07, vdw: 2.4, color: [0.44, 0.83, 1] },
  W: { symbol: "W", atomicNumber: 74, covalent: 1.62, vdw: 2.1, color: [0.13, 0.58, 0.84] },
  Pt: { symbol: "Pt", atomicNumber: 78, covalent: 1.36, vdw: 1.75, color: [0.82, 0.82, 0.88] },
  Au: { symbol: "Au", atomicNumber: 79, covalent: 1.36, vdw: 1.66, color: [1, 0.82, 0.14] },
  Hg: { symbol: "Hg", atomicNumber: 80, covalent: 1.32, vdw: 1.55, color: [0.72, 0.72, 0.82] },
  Pb: { symbol: "Pb", atomicNumber: 82, covalent: 1.46, vdw: 2.02, color: [0.34, 0.35, 0.38] },
  Bi: { symbol: "Bi", atomicNumber: 83, covalent: 1.48, vdw: 2.07, color: [0.62, 0.31, 0.71] },
};

const DEFAULT: ElementData = {
  symbol: "X",
  atomicNumber: 0,
  covalent: 0.8,
  vdw: 1.5,
  color: [1, 0.1, 1],
};

export function getElement(symbol: string): ElementData {
  const key = symbol.trim();
  if (!key) return DEFAULT;
  const proper =
    key.length === 1
      ? key.toUpperCase()
      : key[0].toUpperCase() + key.slice(1).toLowerCase();
  return TABLE[proper] ?? { ...DEFAULT, symbol: proper };
}

export function elementFromLabel(label: string): ElementData {
  const m = label.trim().match(/^([A-Za-z]{1,2})/);
  return getElement(m ? m[1] : "X");
}

const BY_Z = new Map<number, ElementData>();
for (const el of Object.values(TABLE)) {
  BY_Z.set(el.atomicNumber, el);
}

export function elementFromAtomicNumber(z: number): ElementData {
  return BY_Z.get(Math.trunc(z)) ?? { ...DEFAULT, atomicNumber: Math.trunc(z) };
}
