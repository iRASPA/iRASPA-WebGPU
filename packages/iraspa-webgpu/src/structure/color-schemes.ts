/** Element color schemes matching iRASPA-QT SKColorSet. */

export type ColorSchemeName = "jmol" | "rasmol";

function hex(rgb: number): [number, number, number] {
  return [
    ((rgb >> 16) & 0xff) / 255,
    ((rgb >> 8) & 0xff) / 255,
    (rgb & 0xff) / 255,
  ];
}

/** iRASPA SKColorSet::jMol */
const JMOL: Record<string, [number, number, number]> = {
  H: hex(0xffffff),
  He: hex(0xd9ffff),
  Li: hex(0xcc80ff),
  Be: hex(0xc2ff00),
  B: hex(0xffb5b5),
  C: hex(0x909090),
  N: hex(0x3050f8),
  O: hex(0xff0d0d),
  F: hex(0x90e050),
  Ne: hex(0xb3e3f5),
  Na: hex(0xab5cf2),
  Mg: hex(0x8aff00),
  Al: hex(0xbfa6a6),
  Si: hex(0xf0c8a0),
  P: hex(0xff8000),
  S: hex(0xffff30),
  Cl: hex(0x1ff01f),
  Ar: hex(0x80d1e3),
  K: hex(0x8f40d4),
  Ca: hex(0x3dff00),
  Sc: hex(0xe6e6e6),
  Ti: hex(0xbfc2c7),
  V: hex(0xa6a6ab),
  Cr: hex(0x8a99c7),
  Mn: hex(0x9c7ac7),
  Fe: hex(0xe06633),
  Co: hex(0xf090a0),
  Ni: hex(0x50d050),
  Cu: hex(0xc88033),
  Zn: hex(0x7d80b0),
  Ga: hex(0xc28f8f),
  Ge: hex(0x668f8f),
  As: hex(0xbd80e3),
  Se: hex(0xffa100),
  Br: hex(0xa62929),
  Kr: hex(0x5cb8d1),
  Rb: hex(0x702eb0),
  Sr: hex(0x00ff00),
  Y: hex(0x94ffff),
  Zr: hex(0x94e0e0),
  Nb: hex(0x73c2c9),
  Mo: hex(0x54b5b5),
  Tc: hex(0x3b9e9e),
  Ru: hex(0x248f8f),
  Rh: hex(0x0a7d8c),
  Pd: hex(0x006985),
  Ag: hex(0xc0c0c0),
  Cd: hex(0xffd98f),
  In: hex(0xa67573),
  Sn: hex(0x668080),
  Sb: hex(0x9e63b5),
  Te: hex(0xd47a00),
  I: hex(0x940094),
  Xe: hex(0x429eb0),
  Cs: hex(0x57178f),
  Ba: hex(0x00c900),
  La: hex(0x70d4ff),
  W: hex(0x2194d6),
  Pt: hex(0xd0d0e0),
  Au: hex(0xffd123),
  Hg: hex(0xb8b8d0),
  Pb: hex(0x575961),
  Bi: hex(0x9e4fb5),
};

/** iRASPA SKColorSet::rasmol — used by Fancy representation style */
const RASMOL: Record<string, [number, number, number]> = {
  H: hex(0xffffff),
  He: hex(0xffc0cb),
  Li: hex(0xb22222),
  Be: hex(0xff1493),
  B: hex(0x00ff00),
  C: hex(0xc8c8c8),
  N: hex(0x8f8fff),
  O: hex(0xf00000),
  F: hex(0xdaa520),
  Ne: hex(0xff1493),
  Na: hex(0x0000ff),
  Mg: hex(0x228b22),
  Al: hex(0x808090),
  Si: hex(0xdaa520),
  P: hex(0xffa500),
  S: hex(0xffc832),
  Cl: hex(0x00ff00),
  Ar: hex(0xff1493),
  K: hex(0xff1493),
  Ca: hex(0x808090),
  Sc: hex(0xff1493),
  Ti: hex(0x808090),
  V: hex(0xff1493),
  Cr: hex(0x808090),
  Mn: hex(0x808090),
  Fe: hex(0xffa500),
  Co: hex(0xff1493),
  Ni: hex(0xa52a2a),
  Cu: hex(0xa52a2a),
  Zn: hex(0xa52a2a),
  Ga: hex(0xff1493),
  Ge: hex(0xff1493),
  As: hex(0xff1493),
  Se: hex(0xff1493),
  Br: hex(0xa52a2a),
  Kr: hex(0xff1493),
  Rb: hex(0xff1493),
  Sr: hex(0xff1493),
  Y: hex(0xff1493),
  Zr: hex(0xff1493),
  Nb: hex(0xff1493),
  Mo: hex(0xff1493),
  Tc: hex(0xff1493),
  Ru: hex(0xff1493),
  Rh: hex(0xff1493),
  Pd: hex(0xff1493),
  Ag: hex(0x808090),
  Cd: hex(0xff1493),
  In: hex(0xff1493),
  Sn: hex(0xff1493),
  Sb: hex(0xff1493),
  Te: hex(0xff1493),
  I: hex(0xa020f0),
  Xe: hex(0xff1493),
  Cs: hex(0xff1493),
  Ba: hex(0xffa500),
  La: hex(0xff1493),
  W: hex(0xff1493),
  Pt: hex(0xff1493),
  Au: hex(0xdaa520),
  Hg: hex(0xff1493),
  Pb: hex(0xff1493),
  Bi: hex(0xff1493),
};

const SCHEMES: Record<ColorSchemeName, Record<string, [number, number, number]>> =
  {
    jmol: JMOL,
    rasmol: RASMOL,
  };

export function elementColor(
  symbol: string,
  scheme: ColorSchemeName = "jmol",
): [number, number, number] {
  const key = symbol.trim();
  const proper =
    key.length === 1
      ? key.toUpperCase()
      : key.length >= 2
        ? key[0].toUpperCase() + key.slice(1).toLowerCase()
        : key;
  const table = SCHEMES[scheme] ?? JMOL;
  return table[proper] ?? ([1, 0.1, 1] as [number, number, number]);
}
