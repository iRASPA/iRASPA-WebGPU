/**
 * WebGPU compute shaders for iRASPA-QT OpenCL histo-pyramid marching cubes.
 * Tables (tri counts, triTable, offsets3) are bound as storage buffers.
 */

export const HP_COMMON_WGSL = /* wgsl */ `
struct HPParams {
  dimX : u32,
  dimY : u32,
  dimZ : u32,
  S : u32,
  isolevel : f32,
  numLevels : u32,   // P = log2(S)
  triangleCount : u32,
  srcExtent : u32,   // for construct pass
}

fn idx3(p : vec3u, n : u32) -> u32 {
  return p.x + n * (p.y + n * p.z);
}

fn wrap3(p : vec3i, d : vec3i) -> vec3u {
  var x = p.x % d.x;
  var y = p.y % d.y;
  var z = p.z % d.z;
  if (x < 0) { x += d.x; }
  if (y < 0) { y += d.y; }
  if (z < 0) { z += d.z; }
  return vec3u(u32(x), u32(y), u32(z));
}
`;

export const HP_CLASSIFY_WGSL = /* wgsl */ `
${HP_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params : HPParams;
@group(0) @binding(1) var<storage, read> raw : array<f32>;
@group(0) @binding(2) var<storage, read_write> hp0 : array<u32>;
@group(0) @binding(3) var<storage, read> numberOfTriangles : array<u32>;

// cubeOffsets order used by OpenCL classify bit packing
const OFF = array<vec3i, 8>(
  vec3i(0,0,0), vec3i(1,0,0), vec3i(0,0,1), vec3i(1,0,1),
  vec3i(0,1,0), vec3i(1,1,0), vec3i(0,1,1), vec3i(1,1,1)
);
// bit order: 0,1,3,2,4,5,7,6
const BIT_OFF = array<u32, 8>(0u, 1u, 3u, 2u, 4u, 5u, 7u, 6u);

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3u) {
  let S = params.S;
  if (any(gid >= vec3u(S))) { return; }
  let dim = vec3i(i32(params.dimX), i32(params.dimY), i32(params.dimZ));
  let i = idx3(gid, S);
  if (any(gid >= vec3u(params.dimX, params.dimY, params.dimZ))) {
    hp0[i] = 0u;
    return;
  }
  var cubeindex = 0u;
  for (var b = 0u; b < 8u; b++) {
    let q = wrap3(vec3i(gid) + OFF[BIT_OFF[b]], dim);
    let v = raw[idx3(q, S)];
    if (v > params.isolevel) {
      cubeindex |= (1u << b);
    }
  }
  let ntri = numberOfTriangles[cubeindex] & 0xffu;
  hp0[i] = ntri | (cubeindex << 8u);
}
`;

export const HP_CONSTRUCT_WGSL = /* wgsl */ `
${HP_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params : HPParams;
@group(0) @binding(1) var<storage, read> src : array<u32>;
@group(0) @binding(2) var<storage, read_write> dst : array<u32>;
// srcIsHp0: packed in params.triangleCount temporarily as 0/1 flag for construct
// Better: use params.triangleCount field as flag — we'll use a dedicated uniform via isolevel unused...
// Use numLevels: if 1, unpack hp0 low byte.

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3u) {
  let Ns = params.srcExtent;
  let Nd = Ns / 2u;
  if (any(gid >= vec3u(Nd))) { return; }
  let base = gid * 2u;
  var sum = 0u;
  let unpack = params.numLevels; // 1 = unpack low 8 bits of hp0
  for (var oz = 0u; oz < 2u; oz++) {
    for (var oy = 0u; oy < 2u; oy++) {
      for (var ox = 0u; ox < 2u; ox++) {
        let p = base + vec3u(ox, oy, oz);
        var v = src[idx3(p, Ns)];
        if (unpack == 1u) {
          v = v & 0xffu;
        }
        sum += v;
      }
    }
  }
  dst[idx3(gid, Nd)] = sum;
}
`;

export const HP_TRAVERSE_WGSL = /* wgsl */ `
${HP_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params : HPParams;
@group(0) @binding(1) var<storage, read> raw : array<f32>;
@group(0) @binding(2) var<storage, read> hp0 : array<u32>;
@group(0) @binding(3) var<storage, read> hpPyramid : array<u32>; // levels 1..P-1 flat
@group(0) @binding(4) var<storage, read> levelOffset : array<u32>; // P entries; [0]=unused
@group(0) @binding(5) var<storage, read> triTable : array<i32>;
@group(0) @binding(6) var<storage, read> offsets3 : array<i32>;
@group(0) @binding(7) var<storage, read_write> vertices : array<f32>; // 6 floats per vertex

const CUBE_OFF = array<vec3i, 8>(
  vec3i(0,0,0), vec3i(1,0,0), vec3i(0,0,1), vec3i(1,0,1),
  vec3i(0,1,0), vec3i(1,1,0), vec3i(0,1,1), vec3i(1,1,1)
);

fn levelExtent(level : u32) -> u32 {
  // level 0 = S, level k = S/2^k
  return params.S >> level;
}

fn loadCount(level : u32, p : vec3u) -> u32 {
  if (level == 0u) {
    return hp0[idx3(p, params.S)] & 0xffu;
  }
  let ext = levelExtent(level);
  let off = levelOffset[level];
  return hpPyramid[off + idx3(p, ext)];
}

fn scanHPLevel(target : u32, level : u32, cur : vec4u) -> vec4u {
  var neighbors : array<u32, 8>;
  for (var i = 0u; i < 8u; i++) {
    let q = vec3u(vec3i(cur.xyz) + CUBE_OFF[i]);
    neighbors[i] = loadCount(level, q);
  }
  var acc = cur.w + neighbors[0];
  var cmp : array<u32, 8>;
  cmp[0] = select(0u, 1u, acc <= target);
  acc += neighbors[1];
  cmp[1] = select(0u, 1u, acc <= target);
  acc += neighbors[2];
  cmp[2] = select(0u, 1u, acc <= target);
  acc += neighbors[3];
  cmp[3] = select(0u, 1u, acc <= target);
  acc += neighbors[4];
  cmp[4] = select(0u, 1u, acc <= target);
  acc += neighbors[5];
  cmp[5] = select(0u, 1u, acc <= target);
  acc += neighbors[6];
  cmp[6] = select(0u, 1u, acc <= target);
  cmp[7] = 0u;

  var child = 0u;
  for (var i = 0u; i < 8u; i++) { child += cmp[i]; }

  var next = cur;
  let chosen = vec3u(vec3i(cur.xyz) + CUBE_OFF[child]);
  next.x = chosen.x * 2u;
  next.y = chosen.y * 2u;
  next.z = chosen.z * 2u;
  next.w = cur.w;
  for (var i = 0u; i < 8u; i++) {
    next.w += cmp[i] * neighbors[i];
  }
  return next;
}

fn sampleRaw(p : vec3i) -> f32 {
  let dim = vec3i(i32(params.dimX), i32(params.dimY), i32(params.dimZ));
  let q = wrap3(p, dim);
  return raw[idx3(q, params.S)];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3u) {
  let target = gid.x;
  let sum = params.triangleCount;
  if (target >= sum) { return; }

  var cur = vec4u(0u, 0u, 0u, 0u);
  // Traverse from top (P-1) down to 0
  var L = i32(params.numLevels) - 1;
  loop {
    if (L < 0) { break; }
    cur = scanHPLevel(target, u32(L), cur);
    L = L - 1;
  }
  let cubePos = cur.xyz / 2u;
  let prefix = cur.w;
  let packed = hp0[idx3(cubePos, params.S)];
  let cubeindex = (packed >> 8u) & 0xffu;
  let localTri = target - prefix;

  let dim = vec3i(i32(params.dimX), i32(params.dimY), i32(params.dimZ));
  for (var v = 0u; v < 3u; v++) {
    let edgeIdx = u32(triTable[cubeindex * 16u + localTri * 3u + v]);
    let o = edgeIdx * 6u;
    let p0 = vec3i(
      i32(cubePos.x) + offsets3[o],
      i32(cubePos.y) + offsets3[o + 1u],
      i32(cubePos.z) + offsets3[o + 2u],
    );
    let p1 = vec3i(
      i32(cubePos.x) + offsets3[o + 3u],
      i32(cubePos.y) + offsets3[o + 4u],
      i32(cubePos.z) + offsets3[o + 5u],
    );

    let fd0 = vec3f(
      -sampleRaw(p0 + vec3i(1,0,0)) + sampleRaw(p0 + vec3i(-1,0,0)),
      -sampleRaw(p0 + vec3i(0,1,0)) + sampleRaw(p0 + vec3i(0,-1,0)),
      -sampleRaw(p0 + vec3i(0,0,1)) + sampleRaw(p0 + vec3i(0,0,-1)),
    );
    let fd1 = vec3f(
      -sampleRaw(p1 + vec3i(1,0,0)) + sampleRaw(p1 + vec3i(-1,0,0)),
      -sampleRaw(p1 + vec3i(0,1,0)) + sampleRaw(p1 + vec3i(0,-1,0)),
      -sampleRaw(p1 + vec3i(0,0,1)) + sampleRaw(p1 + vec3i(0,0,-1)),
    );

    let value0 = sampleRaw(p0);
    let value1 = sampleRaw(p1);
    var diff = 0.0;
    let denom = value1 - value0;
    if (abs(denom) > 1e-12) {
      diff = (params.isolevel - value0) / denom;
    }
    let vertex = vec3f(f32(p0.x), f32(p0.y), f32(p0.z)) +
      (vec3f(f32(p1.x), f32(p1.y), f32(p1.z)) - vec3f(f32(p0.x), f32(p0.y), f32(p0.z))) * diff;
    let scaled = vec3f(
      vertex.x / f32(params.dimX),
      vertex.y / f32(params.dimY),
      vertex.z / f32(params.dimZ),
    );
    var normal = fd0 + (fd1 - fd0) * diff;
    let nlen = length(normal);
    if (nlen > 1e-12) {
      normal = normal / nlen;
    }

    let outBase = (target * 3u + v) * 6u;
    vertices[outBase + 0u] = scaled.x;
    vertices[outBase + 1u] = scaled.y;
    vertices[outBase + 2u] = scaled.z;
    vertices[outBase + 3u] = normal.x;
    vertices[outBase + 4u] = normal.y;
    vertices[outBase + 5u] = normal.z;
  }
}
`;
