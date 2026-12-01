import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import {
  parseCIF,
  parseMMCIF,
  parseXYZ,
  parseXYZTrajectory,
  parsePOSCAR,
  parsePDB,
  parsePDBTrajectory,
  makeSupercell,
  structureToCIF,
  cartesianToFractional,
  fractionalToCartesian,
  decodeBinaryTrajectory,
  applyAtomStyle,
  parseCHGCAR,
  cellFromLengthsAngles,
  cellLengthsAngles,
  getElement,
  findSettingByHall,
  findSettingByHM,
  findSettingByNumber,
  fullSeitzMatrices,
  buildCrystalStructure,
  parseCifSymmetryOperation,
} from "../packages/iraspa-webgpu/dist/iraspa-webgpu.js";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const data = (name) => readFileSync(resolve(root, "examples/data", name), "utf8");

const cif = parseCIF(data("demo.cif"));
const mmcif = parseMMCIF(data("demo.mmcif"));
const xyz = parseXYZ(data("demo.xyz"));
const traj = parseXYZTrajectory(data("demo_traj.xyz"));
const poscar = parsePOSCAR(data("demo.poscar"));
const pdb = parsePDB(data("demo.pdb"));
const pdbTraj = parsePDBTrajectory(data("demo_traj.pdb"));

if (cif.atoms.length < 4) throw new Error(`CIF too few atoms: ${cif.atoms.length}`);
if (!cif.cell) throw new Error("CIF missing cell");
if (mmcif.atoms.length < 3) throw new Error(`mmCIF too few atoms: ${mmcif.atoms.length}`);
if (xyz.atoms.length !== 5) throw new Error(`XYZ expected 5 atoms, got ${xyz.atoms.length}`);
if (traj.length !== 8) throw new Error(`XYZ traj expected 8 frames, got ${traj.length}`);
if (traj[0].atoms.length !== 3) throw new Error("XYZ traj frame 0 expected 3 atoms");
if (traj[1].bonds.length !== traj[0].bonds.length) {
  throw new Error("XYZ traj should share bonds from frame 0");
}
if (poscar.atoms.length !== 2) throw new Error(`POSCAR expected 2 atoms, got ${poscar.atoms.length}`);
if (!poscar.cell) throw new Error("POSCAR missing cell");
if (pdb.atoms.length < 2) throw new Error("PDB too few atoms");
if (pdbTraj.length !== 5) throw new Error(`PDB traj expected 5 models, got ${pdbTraj.length}`);
if (pdbTraj[0].atoms.length !== 3) throw new Error("PDB traj model 0 expected 3 atoms");
if (pdbTraj[2].bonds.length !== pdbTraj[0].bonds.length) {
  throw new Error("PDB traj should share bonds from model 0");
}

const sc = makeSupercell(poscar, 2, 2, 2);
if (sc.atoms.length !== 16) {
  throw new Error(`Supercell expected 16 atoms, got ${sc.atoms.length}`);
}

// CIF round-trip (P1 export → reparse)
const cifOut = structureToCIF(cif, "roundtrip");
const cif2 = parseCIF(cifOut);
if (cif2.atoms.length !== cif.atoms.length) {
  throw new Error(`CIF roundtrip atom count ${cif2.atoms.length} != ${cif.atoms.length}`);
}
const f0 = cartesianToFractional(cif.cell, cif.atoms[0].position);
const back = fractionalToCartesian(cif.cell, f0);
const derr = Math.hypot(
  back[0] - cif.atoms[0].position[0],
  back[1] - cif.atoms[0].position[1],
  back[2] - cif.atoms[0].position[2],
);
if (derr > 1e-6) throw new Error(`frac↔cart error ${derr}`);

// Compact (binary) trajectory: the PDB trajectory as float32 and as 16-bit integers
{
  const nAtoms = pdbTraj[0].atoms.length;
  const flat = pdbTraj.flatMap((f) => f.atoms.flatMap((a) => a.position));
  const elements = pdbTraj[0].atoms.map((a) => a.element);
  const f32 = Buffer.from(new Float32Array(flat).buffer).toString("base64");
  const origin = [0, 1, 2].map((d) => Math.min(...flat.filter((_, i) => i % 3 === d)));
  const scale = [0, 1, 2].map(
    (d) => (Math.max(...flat.filter((_, i) => i % 3 === d)) - origin[d]) / 65535 || 1,
  );
  const q = new Uint16Array(flat.map((x, i) => Math.round((x - origin[i % 3]) / scale[i % 3])));
  const i16 = Buffer.from(q.buffer).toString("base64");
  for (const [spec, tol] of [
    [{ elements, positions: f32 }, 1e-5],
    [{ elements, positions: i16, encoding: "i16", origin, scale }, 1e-3],
  ]) {
    const frames = decodeBinaryTrajectory(spec);
    if (frames.length !== pdbTraj.length) throw new Error("binary traj: wrong number of frames");
    if (frames[0].atoms.length !== nAtoms) throw new Error("binary traj: wrong number of atoms");
    if (frames[1].bonds.length !== pdbTraj[1].bonds.length) throw new Error("binary traj: bonds differ");
    frames.forEach((f, k) =>
      f.atoms.forEach((a, i) =>
        a.position.forEach((x, d) => {
          if (Math.abs(x - pdbTraj[k].atoms[i].position[d]) > tol) throw new Error("binary traj: position differs");
        }),
      ),
    );
  }
  if (decodeBinaryTrajectory({ elements, positions: f32, bonds: false })[0].bonds.length !== 0) {
    throw new Error("binary traj: bonds: false should give no bonds");
  }
  let threw = false;
  try {
    decodeBinaryTrajectory({ elements, positions: "AAAA" });
  } catch {
    threw = true;
  }
  if (!threw) throw new Error("binary traj: a truncated array should throw");
}

// A cell per frame (NPT): cells differ between frames, bonds are generated per frame
{
  const positions = Buffer.from(new Float32Array([0, 0, 0, 0.9, 0, 0, 0, 0, 0, 3.9, 0, 0]).buffer).toString("base64");
  const frames = decodeBinaryTrajectory({
    elements: ["H", "H"],
    positions,
    cell: [
      [10, 10, 10, 90, 90, 90],
      [4.5, 4.5, 4.5, 90, 90, 90],
    ],
  });
  if (frames.length !== 2) throw new Error("per-frame cell: expected 2 frames");
  if (Math.abs(frames[0].cell.a[0] - 10) > 1e-9 || Math.abs(frames[1].cell.a[0] - 4.5) > 1e-9) {
    throw new Error("per-frame cell: wrong cells");
  }
  // frame 0: bonded directly; frame 1: 3.9 apart, bonded through the periodic boundary of the 4.5 cell
  if (frames[0].bonds.length !== 1 || frames[0].bonds[0].imageOffset) throw new Error("per-frame cell: bond of frame 0");
  if (frames[1].bonds.length !== 1 || !frames[1].bonds[0].imageOffset) throw new Error("per-frame cell: bond of frame 1");
  let threw = false;
  try {
    decodeBinaryTrajectory({ elements: ["H", "H"], positions, cell: [[10, 10, 10, 90, 90, 90]] });
  } catch {
    threw = true;
  }
  if (!threw) throw new Error("per-frame cell: a wrong number of cells should throw");
}

// Atom styles and selections (PDB residue names and atom names)
{
  const text = [
    "MODEL        1",
    "ATOM      1  CH3 ACE A   1      -3.044   0.593   0.977  1.00  0.00           C",
    "ATOM      2  O   ACE A   1      -0.994   1.797   1.127  1.00  0.00           O",
    "ATOM      3  CA  ALA A   2       0.616  -0.501   0.838  1.00  0.00           C",
    "ATOM      4  HA  ALA A   2       0.999   0.256   1.519  1.00  0.00           H",
    "ENDMDL",
    "MODEL        2",
    "ATOM      1  CH3 ACE A   1      -3.044   0.593   0.977  1.00  0.00           C",
    "ATOM      2  O   ACE A   1      -0.994   1.797   1.127  1.00  0.00           O",
    "ATOM      3  CA  ALA A   2       0.616  -0.501   0.838  1.00  0.00           C",
    "ATOM      4  HA  ALA A   2       0.999   0.256   1.519  1.00  0.00           H",
    "ENDMDL",
  ].join("\n");
  const frames = parsePDBTrajectory(text);
  if (frames[0].atoms[2].resName !== "ALA" || frames[0].atoms[2].resSeq !== 2) throw new Error("PDB residue fields");
  const count = (sel, style) => applyAtomStyle(frames, sel, style);
  if (count({ resnames: "ala" }, { color: [1, 0, 0] }) !== 2) throw new Error("select by residue name");
  if (count({ resnames: "ALA", elements: "H" }, { hidden: true }) !== 1) throw new Error("select residue and element");
  if (count({ names: ["CA", "O"] }, { radius: 0.7 }) !== 2) throw new Error("select by atom name");
  if (count({ indices: [0] }, { color: [0, 0, 1] }) !== 1) throw new Error("select by index");
  if (count(null, { radius: null }) !== 4) throw new Error("empty selection selects all atoms");
  for (const f of frames) {
    const [a0, a1, a2, a3] = f.atoms;
    if (a0.color?.[2] !== 1 || a1.color || a2.color?.[0] !== 1 || a3.color?.[0] !== 1) throw new Error("colours not applied to all frames");
    if (!a3.hidden || a2.hidden) throw new Error("hidden not applied");
    if (f.atoms.some((a) => a.radius !== undefined)) throw new Error("radius: null should remove the override");
  }
  const sc = makeSupercell({ ...frames[0], cell: cif.cell }, 2, 1, 1);
  if (sc.atoms.filter((a) => a.hidden).length !== 2) throw new Error("supercell should keep atom styles");
  let threw = false;
  try {
    applyAtomStyle(frames, null, { radius: -1 });
  } catch {
    threw = true;
  }
  if (!threw) throw new Error("a negative radius should throw");
}

// ---- ported from raspa3 symmetrykit / mathkit (Nov 2026 corrections) ----
const check = (condition, message) => {
  if (!condition) throw new Error(message);
};
const throws = (fn, message, pattern) => {
  let error = null;
  try {
    fn();
  } catch (e) {
    error = e;
  }
  if (!error) throw new Error(`${message}: should throw`);
  if (pattern && !pattern.test(String(error.message))) {
    throw new Error(`${message}: unexpected error '${error.message}'`);
  }
};
const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;

// Space-group database: every standard setting decodes to as many distinct operations as its order,
// and they form a group (closed under composition, translations modulo the lattice)
{
  const key = (m) => `${m.R.join(",")}|${m.t.map((x) => ((x % 24) + 24) % 24).join(",")}`;
  const compose = (a, b) => {
    const R = [];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        R.push(a.R[3 * i] * b.R[j] + a.R[3 * i + 1] * b.R[3 + j] + a.R[3 * i + 2] * b.R[6 + j]);
      }
    }
    const t = [0, 1, 2].map(
      (i) => a.R[3 * i] * b.t[0] + a.R[3 * i + 1] * b.t[1] + a.R[3 * i + 2] * b.t[2] + a.t[i],
    );
    return { R, t };
  };
  const isGroup = (setting) => {
    const ops = fullSeitzMatrices(setting);
    const keys = new Set(ops.map(key));
    if (ops.length !== setting.o || keys.size !== setting.o) return false;
    for (const a of ops) for (const b of ops) if (!keys.has(key(compose(a, b)))) return false;
    return true;
  };
  const settings = [];
  for (let number = 1; number <= 230; number++) {
    const setting = findSettingByNumber(number);
    check(setting && setting.sg === number && setting.std, `space group ${number}: no standard setting`);
    settings.push(setting);
  }
  // the origin-choice-1 settings whose inversion centre is not at the origin (their centrosymmetric half
  // used to be built with the wrong translation)
  for (const hm of ["P n n n", "P b a n", "P m m n", "C c c a", "F d d d", "P 4/n", "I 41/a", "P 42/n n m",
    "I 41/a m d", "P n -3", "F d -3", "P n -3 n", "P n -3 m", "F d -3 m", "F d -3 c"]) {
    const setting = findSettingByHM(`${hm} :1`);
    check(setting && setting.x === "1", `${hm} :1 not found`);
    settings.push(setting);
  }
  for (const setting of settings) check(isGroup(setting), `Hall ${setting.n} (${setting.hm}): operations are no group`);
  check(findSettingByNumber(0) === null && findSettingByNumber(231) === null, "space group numbers out of range");
  check(findSettingByNumber(48).n === 229, "P n n n: the standard setting is origin choice 2");

  // P n n n :1 has its inversion at (1/4,1/4,1/4): -x+1/2,-y+1/2,-z+1/2
  const pnnn1 = fullSeitzMatrices(findSettingByHM("P n n n :1")).map(key);
  check(pnnn1.includes("-1,0,0,0,-1,0,0,0,-1|12,12,12"), "P n n n :1: inversion through (1/4,1/4,1/4)");
}

// Diamond in both origin choices of F d -3 m: 8 atoms per cell either way
{
  const one = buildCrystalStructure({ cell: [3.567, 3.567, 3.567], spacegroup: "F d -3 m :1", sites: [["C", 0, 0, 0]] });
  const two = buildCrystalStructure({ cell: [3.567, 3.567, 3.567], spacegroup: "F d -3 m :2", sites: [["C", 0.125, 0.125, 0.125]] });
  check(one.atoms.length === 8, `diamond, origin choice 1: ${one.atoms.length} atoms`);
  check(two.atoms.length === 8, `diamond, origin choice 2: ${two.atoms.length} atoms`);
  check(one.bonds.length === 16 && two.bonds.length === 16, "diamond: 16 bonds per cell");
}

// Symbol lookups (SKSpaceGroup::HallNumber, HallNumberFromHMString)
{
  // a stripped match of an earlier setting does not pre-empt an exact match of a later one
  check(findSettingByHall("P 32").sg === 145, "Hall 'P 32' is P 32");
  check(findSettingByHall("P 3 2").sg === 149, "Hall 'P 3 2' is P 3 1 2");
  check(findSettingByHM("P 3 1 2").sg === 149, "H-M 'P 3 1 2'");
  check(findSettingByHM("P 31 1 2").sg === 151, "H-M 'P 31 1 2'");
  check(findSettingByHM("P312").sg === 149, "H-M 'P312' is the first of the stripped matches");
  check(findSettingByHall("-p 2ac 2n").sg === 62 && findSettingByHall("-P2ac2n").sg === 62, "Hall of P n m a");
  check(findSettingByHM("'P n m a'").sg === 62 && findSettingByHM("Pnma").sg === 62, "H-M of P n m a");
  // setting qualifiers after a colon; without one the standard setting
  check(findSettingByHM("Fd-3m").n === 526 && findSettingByHM("F d -3 m").x === "2", "F d -3 m: standard setting");
  check(findSettingByHM("F d -3 m :1").n === 525 && findSettingByHM("Fd-3m:2").n === 526, "F d -3 m: origin choices");
  check(findSettingByHM("'F d -3 m :1'").n === 525, "quoted symbol with a qualifier");
  const rhombohedral = findSettingByHM("R -3 m :R");
  const hexagonal = findSettingByHM("R -3 m :H");
  check(rhombohedral && rhombohedral.q === "R" && rhombohedral.o === 12, "R -3 m on rhombohedral axes");
  check(hexagonal && hexagonal.q === "H" && hexagonal.o === 36, "R -3 m on hexagonal axes");
  check(findSettingByHM("H -3 m").n === hexagonal.n && findSettingByHM("H-3m").n === hexagonal.n, "H-prefixed symbol");
  check(findSettingByHM("P 1 21/c 1 :2") === null, "a qualifier no setting carries");
  // the pairs of group 68 that share a Hall symbol
  check(findSettingByHall("C 2 2 -1ac").n === 322, "group 68: the bare Hall symbol gives the first of the pair");
  check(findSettingByHall("C 2 2 -1ac :ba-c").n === 324, "group 68: the qualifier selects the second");
  check(findSettingByHall("unknown") === null && findSettingByHM("unknown") === null, "the placeholder entry is no setting");
}

// CIF symmetry operations (SKSpaceGroup::parseCifSymmetryOperation)
{
  const op = parseCifSymmetryOperation("'-y+1/2, x-y, z+0.3333'");
  check(op && op.R.join(",") === "0,-1,0,1,-1,0,0,0,1", "operation rotation");
  check(near(op.t[0], 0.5) && op.t[1] === 0 && near(op.t[2], 0.3333), "operation translation");
  const decimal = parseCifSymmetryOperation("0.25+Y, .5-x, -1/4+Z");
  check(decimal && decimal.R.join(",") === "0,1,0,-1,0,0,0,0,1", "decimal-first operation");
  check(near(decimal.t[0], 0.25) && near(decimal.t[1], 0.5) && near(decimal.t[2], -0.25), "decimal translations");
  for (const bad of ["x,x,x", "2x,y,z", "x+x,y,z", "x,y,z,", "x,y", "xx,y,z", "x1/2,y,z", "x,y,alert(1)",
    "1/0+x,y,z", "x,y,z+.", "x,y,z+1/", "x,,z", "", "x,y,z+1e3", "x*2,y,z"]) {
    check(parseCifSymmetryOperation(bad) === null, `malformed operation '${bad}' should be refused`);
  }

  const cifText = (operations, eol = "\n") =>
    [
      "data_test",
      "_cell_length_a 10.0",
      "_cell_length_b 10.0",
      "_cell_length_c 10.0",
      "_cell_angle_alpha 90",
      "_cell_angle_beta 90",
      "_cell_angle_gamma 90",
      "_symmetry_space_group_name_H-M 'P -1'",
      "loop_",
      "_symmetry_equiv_pos_as_xyz",
      ...operations,
      "loop_",
      "_atom_site_label",
      "_atom_site_type_symbol",
      "_atom_site_fract_x",
      "_atom_site_fract_y",
      "_atom_site_fract_z",
      "C1 C 0.1 0.2 0.3",
      "",
    ].join(eol);
  // decimal translations, and an operation that is not one is left out
  const listed = parseCIF(cifText(["'x, y, z'", "'-x+0.5, -y, z+0.5'", "'x, y, bogus'"]));
  check(listed.atoms.length === 2, `CIF listed operations: ${listed.atoms.length} atoms`);
  const p = listed.atoms[1].position;
  check(near(p[0], 4) && near(p[1], 8) && near(p[2], 8), "CIF decimal translation applied");
  // an id before the operation, quoted or not
  check(parseCIF(cifText(["1 'x, y, z'", "2 '-x, -y, -z'"])).atoms.length === 2, "CIF operations with ids (quoted)");
  check(parseCIF(cifText(["1 x,y,z", "2 -x,-y,-z"])).atoms.length === 2, "CIF operations with ids");
  // operations are parsed, never evaluated
  globalThis.__cifEvaluated = false;
  const hostile = parseCIF(cifText(["x,y,z", "x,y,(globalThis.__cifEvaluated=true,z)"]));
  check(globalThis.__cifEvaluated === false, "a CIF operation must not be evaluated as code");
  check(hostile.atoms.length === 1, "CIF hostile operation left out");
  // none of the listed operations is one: the named group (P -1) is used
  check(parseCIF(cifText(["foo", "bar"])).atoms.length === 2, "CIF falls back on the named group");
  // carriage returns alone as line ends
  check(parseCIF(cifText(["x,y,z", "-x,-y,-z"], "\r")).atoms.length === 2, "CIF with CR line ends");
  check(parseCIF(cifText(["x,y,z", "-x,-y,-z"], "\r\n")).atoms.length === 2, "CIF with CRLF line ends");
}

// Cell from lengths and angles (double3x3::fromCellParameters): exact zeros for right angles
{
  const cubic = cellFromLengthsAngles(10, 11, 12, 90, 90, 90);
  check(cubic.b[0] === 0 && cubic.b[1] === 11 && cubic.c[0] === 0 && cubic.c[1] === 0 && cubic.c[2] === 12,
    "orthogonal cell has exact zeros");
  const hex = cellFromLengthsAngles(3, 3, 5, 90, 90, 120);
  check(hex.c[0] === 0 && hex.c[1] === 0 && hex.c[2] === 5 && near(hex.b[0], -1.5, 1e-12), "hexagonal cell");
  const tri = cellLengthsAngles(cellFromLengthsAngles(5, 6, 7, 80, 95, 103));
  check(near(tri.a, 5, 1e-12) && near(tri.b, 6, 1e-12) && near(tri.c, 7, 1e-12), "triclinic lengths round trip");
  check(near(tri.alpha, 80, 1e-10) && near(tri.beta, 95, 1e-10) && near(tri.gamma, 103, 1e-10), "triclinic angles round trip");
  // collinear axes: the angle is clamped, not NaN
  const flat = cellLengthsAngles({ a: [1, 0, 0], b: [3, 0, 0], c: [0.1 + 0.2, 0, 0] });
  check(flat.gamma === 0 && flat.beta === 0 && !Number.isNaN(flat.alpha), "collinear axes give no NaN angle");
}

// Van der Waals radii as in SKElement
check(getElement("Ti").vdw === 1.87 && getElement("La").vdw === 2.4 && getElement("Fe").vdw === 1.94, "element vdW radii");

// POSCAR (SKPOSCARParser)
{
  const make = (o = {}) =>
    [
      o.comment ?? "test",
      o.scale ?? "1.0",
      ...(o.lattice ?? ["4.0 0.0 0.0", "0.0 5.0 0.0", "0.0 0.0 6.0"]),
      ...(o.species ?? ["Si O", "1 2"]),
      ...(o.mode ?? ["Direct"]),
      ...(o.atoms ?? ["0.0 0.0 0.0", "0.5 0.5 0.5", "0.25 0.25 0.25"]),
      "",
    ].join(o.eol ?? "\n");
  const position = (text, index) => parsePOSCAR(text).atoms[index].position;
  const same = (a, b, tol = 1e-9) => near(a[0], b[0], tol) && near(a[1], b[1], tol) && near(a[2], b[2], tol);

  const plain = parsePOSCAR(make());
  check(plain.atoms.length === 3 && plain.atoms[0].element === "Si" && plain.atoms[2].element === "O", "POSCAR species");
  check(same(plain.atoms[1].position, [2, 2.5, 3]), "POSCAR direct coordinates");
  check(plain.atoms[0].fixed === undefined, "POSCAR without selective dynamics has no fixed flags");

  // a number is its whole token, with the Fortran D exponent
  check(same(position(make({ atoms: ["0.5D-01 0.25d+00 5.0E-1", "0 0 0", "0 0 0"] }), 0), [0.2, 1.25, 3]), "POSCAR D exponents");
  check(near(parsePOSCAR(make({ scale: "0.2D+01" })).cell.a[0], 8), "POSCAR D exponent in the scaling factor");
  throws(() => parsePOSCAR(make({ atoms: ["0.5abc 0 0", "0 0 0", "0 0 0"] })), "POSCAR trailing garbage", /not a number/);
  throws(() => parsePOSCAR(make({ atoms: ["nan 0 0", "0 0 0", "0 0 0"] })), "POSCAR nan", /not a number/);
  throws(() => parsePOSCAR(make({ scale: "inf" })), "POSCAR inf scaling factor", /not a number/);
  throws(() => parsePOSCAR(make({ lattice: ["4.0 0.0 x", "0.0 5.0 0.0", "0.0 0.0 6.0"] })), "POSCAR lattice", /not a number/);

  // '!' and '#' comments, comment-only lines, blank lines and an empty comment line
  const commented = parsePOSCAR(
    make({
      comment: "",
      scale: "1.0 ! scaling",
      lattice: ["# the cell", "4.0 0.0 0.0 # a", "", "0.0 5.0 0.0 ! b", "0.0 0.0 6.0"],
      atoms: ["0.0 0.0 0.0 ! Si", "! a comment-only line", "0.5 0.5 0.5", "0.25 0.25 0.25"],
    }),
  );
  check(commented.atoms.length === 3 && same(commented.atoms[1].position, [2, 2.5, 3]), "POSCAR comments");
  check(same(commented.cell.b, [0, 5, 0]), "POSCAR cell with comments");

  // zero scaling factor, zero volume
  throws(() => parsePOSCAR(make({ scale: "0.0" })), "POSCAR zero scaling factor", /scaling factor is zero/);
  throws(() => parsePOSCAR(make({ lattice: ["1 0 0", "2 0 0", "0 0 1"] })), "POSCAR zero volume", /zero volume/);
  // a negative scaling factor is the volume of the cell
  const byVolume = parsePOSCAR(make({ scale: "-960.0" }));
  check(same(byVolume.cell.a, [8, 0, 0]) && same(byVolume.cell.c, [0, 0, 12]), "POSCAR negative scaling factor is the volume");
  // Cartesian positions are scaled like the lattice vectors; only the first letter of the mode counts
  check(same(position(make({ scale: "2.0", mode: ["Cart"], atoms: ["0 0 0", "1.0 1.5 2.0", "0 0 0"] }), 1), [2, 3, 4]), "POSCAR scaled Cartesian");
  check(same(position(make({ mode: ["kartesisch"], atoms: ["0 0 0", "1.0 1.5 2.0", "0 0 0"] }), 1), [1, 1.5, 2]), "POSCAR 'K' mode");
  throws(() => parsePOSCAR(make({ mode: ["Fractional"] })), "POSCAR unknown mode", /Direct or Cartesian/);

  // selective dynamics: the flags are checked and kept ('F' fixes the atom along that vector)
  const selective = parsePOSCAR(
    make({ mode: ["Selective dynamics", "Direct"], atoms: ["0 0 0 T T F", "0.5 0.5 0.5 .FALSE. .TRUE. f", "0.25 0.25 0.25 t t t"] }),
  );
  check(selective.atoms[0].fixed.join() === "false,false,true", "POSCAR selective dynamics flags");
  check(selective.atoms[1].fixed.join() === "true,false,true" && selective.atoms[2].fixed.join() === "false,false,false", "POSCAR Fortran logicals");
  throws(() => parsePOSCAR(make({ mode: ["Selective dynamics", "Direct"], atoms: ["0 0 0 T T X", "0 0 0 T T T", "0 0 0 T T T"] })), "POSCAR bad flag", /selective dynamics flag/);
  throws(() => parsePOSCAR(make({ mode: ["Selective dynamics", "Direct"] })), "POSCAR missing flags", /incomplete atom coordinate line/);

  // carriage returns end a line, alone or before a line feed
  for (const eol of ["\r", "\r\n"]) {
    const dos = parsePOSCAR(make({ eol }));
    check(dos.atoms.length === 3 && same(dos.atoms[1].position, [2, 2.5, 3]), "POSCAR carriage returns");
  }

  // species: counts without symbols (VASP 4), POTCAR variants, malformed counts
  const legacy = parsePOSCAR(make({ species: ["1 2"] }));
  check(legacy.atoms.length === 3 && legacy.atoms[0].element === "H" && legacy.atoms[1].element === "He", "POSCAR without element symbols");
  const variant = parsePOSCAR(make({ species: ["Fe_pv O_s/5ae3c0", "1 2"] }));
  check(variant.atoms[0].element === "Fe" && variant.atoms[2].element === "O", "POSCAR POTCAR variants");
  throws(() => parsePOSCAR(make({ species: ["Si O", "1 -2"] })), "POSCAR negative count", /negative species count/);
  throws(() => parsePOSCAR(make({ species: ["Si O", "1 2.5"] })), "POSCAR fractional count", /expected species count/);
  throws(() => parsePOSCAR(make({ species: ["Si O", "3"] })), "POSCAR count mismatch", /does not match/);
  throws(() => parsePOSCAR(make({ atoms: ["0 0 0", "0.5 0.5 0.5"] })), "POSCAR truncated", /unexpected end of file/);
  throws(() => parsePOSCAR(""), "POSCAR empty", /missing universal scaling factor/);
}

// CHGCAR shares the POSCAR header
{
  const chgcar = parseCHGCAR(data("demo.chgcar"));
  check(chgcar.atoms.length === 1 && chgcar.volume.dimensions.join() === "16,16,16", "CHGCAR demo");
  const byVolume = parseCHGCAR(data("demo.chgcar").replace("\n1.0\n", "\n-1000.0\n"));
  check(near(byVolume.cell.a[0], 10) && near(byVolume.atoms[0].position[0], 5), "CHGCAR negative scaling factor is the volume");
}

const pbcBonds = cif.bonds.filter((b) => b.imageOffset).length;
console.log("parser tests OK", {
  cifAtoms: cif.atoms.length,
  cifBonds: cif.bonds.length,
  cifPbcBonds: pbcBonds,
  cifRoundtripAtoms: cif2.atoms.length,
  mmcifAtoms: mmcif.atoms.length,
  xyzAtoms: xyz.atoms.length,
  xyzTrajFrames: traj.length,
  poscarAtoms: poscar.atoms.length,
  pdbAtoms: pdb.atoms.length,
  pdbTrajFrames: pdbTraj.length,
  supercellAtoms: sc.atoms.length,
});
