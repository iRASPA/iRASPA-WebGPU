export const FRAME_UNIFORM_WGSL = /* wgsl */ `
struct FrameUniforms {
  mvp : mat4x4f,
  modelView : mat4x4f,
  // xyz = light direction in *eye* space (headlight), w = diffuse
  lightDir : vec4f,
  ambient : vec4f,
  // xyz = world-space camera position (picking / debug), w = specular
  cameraPos : vec4f,
  // x = bondHDR (0/1), y = bondHDRExposure, z = orthographic (0/1)
  bondHDR : vec4f,
  projection : mat4x4f,
}

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
`;

export const AO_PARAMS_WGSL = /* wgsl */ `
struct AOParams {
  enabled : u32,
  patchNumber : u32,
  patchSize : f32,
  invTextureSize : f32,
  atomHue : f32,
  atomSaturation : f32,
  atomValue : f32,
  atomHDRExposure : f32,
  atomHDR : u32,
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
}
`;

/**
 * iRASPA OpenGLAtom*ImposterShader — screen-aligned billboard spheres.
 * Ortho: disk N=(x,y,√(1-x²-y²)); Persp: ray–sphere; both rewrite frag depth
 * from the sphere hit (WebGPU NDC z ∈ [0,1]).
 */
export const ATOM_SHADER_WGSL = /* wgsl */ `
${FRAME_UNIFORM_WGSL}
${AO_PARAMS_WGSL}

struct AtomInstance {
  position : vec4f,
  color : vec4f,
  scale : vec4f,
}

@group(0) @binding(1) var<storage, read> atoms : array<AtomInstance>;
@group(0) @binding(2) var<uniform> aoParams : AOParams;
@group(0) @binding(3) var aoTexture : texture_2d<f32>;
@group(0) @binding(4) var aoSampler : sampler;

struct VSOut {
  @builtin(position) position : vec4f,
  @location(0) color : vec3f,
  // Sample interpolation: with multisampling the sphere is then evaluated
  // (silhouette, depth) for every sample, which is what smooths its edges
  // and its intersections. Without multisampling it changes nothing.
  @location(1) @interpolate(perspective, sample) texcoord : vec2f,
  @location(2) eyeCenter : vec3f,
  @location(3) @interpolate(perspective, sample) fragPos : vec3f,
  @location(4) @interpolate(flat) radius : f32,
  @location(5) @interpolate(flat) k1 : f32,
  @location(6) @interpolate(flat) k2 : f32,
  @location(7) @interpolate(flat) useAO : f32,
  @location(8) worldCenter : vec3f,
}

struct FSOut {
  @location(0) color : vec4f,
  @builtin(frag_depth) depth : f32,
}

fn textureCoordinateForSphereSurfacePosition(sphereSurfacePosition : vec3f) -> vec2f {
  let absoluteSphereSurfacePosition = abs(sphereSurfacePosition);
  let d = absoluteSphereSurfacePosition.x + absoluteSphereSurfacePosition.y + absoluteSphereSurfacePosition.z;
  if (sphereSurfacePosition.z > 0.0) {
    return sphereSurfacePosition.xy / d;
  }
  return sign(sphereSurfacePosition.xy) * (1.0 - absoluteSphereSurfacePosition.yx / d);
}

fn rgb2hsv(c : vec3f) -> vec3f {
  let K = vec4f(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
  let p = mix(vec4f(c.bg, K.wz), vec4f(c.gb, K.xy), step(c.b, c.g));
  let q = mix(vec4f(p.xyw, c.r), vec4f(c.r, p.yzx), step(p.x, c.r));
  let d = q.x - min(q.w, q.y);
  let e = 1.0e-10;
  return vec3f(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

fn hsv2rgb(c : vec3f) -> vec3f {
  let K = vec4f(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
  let p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
  return c.z * mix(K.xxx, clamp(p - K.xxx, vec3f(0.0), vec3f(1.0)), c.y);
}

// Eye-space normal → world (view is orthonormal world→eye)
fn eyeNormalToWorld(nEye : vec3f) -> vec3f {
  return normalize(vec3f(
    dot(frame.modelView[0].xyz, nEye),
    dot(frame.modelView[1].xyz, nEye),
    dot(frame.modelView[2].xyz, nEye),
  ));
}

fn depthFromEye(eye : vec3f) -> f32 {
  let clip = frame.projection * vec4f(eye, 1.0);
  // Projection is WebGPU-style (NDC z ∈ [0,1])
  return clip.z / max(clip.w, 1e-6);
}

@vertex
fn vs_main(
  @location(0) quad : vec2f,
  @builtin(instance_index) instanceIdx : u32,
) -> VSOut {
  let inst = atoms[instanceIdx];
  let radius = inst.scale.x;
  let orthographic = frame.bondHDR.z > 0.5;
  // Perspective: 1.5× quad so silhouette stays inside (iRASPA)
  let k = select(1.5, 1.0, orthographic);

  var eye = frame.modelView * vec4f(inst.position.xyz, 1.0);
  let eyeCenter = eye.xyz;
  eye.x += k * radius * quad.x;
  eye.y += k * radius * quad.y;

  let clip = frame.projection * eye;

  var out : VSOut;
  out.position = clip;
  out.color = inst.color.xyz;
  out.texcoord = quad;
  out.eyeCenter = eyeCenter;
  out.fragPos = eye.xyz;
  out.radius = radius;
  let patchNumber = max(aoParams.patchNumber, 1u);
  out.k1 = f32(instanceIdx % patchNumber);
  out.k2 = f32(instanceIdx / patchNumber);
  out.useAO = inst.scale.w;
  out.worldCenter = inst.position.xyz;
  return out;
}

@fragment
fn fs_main(in : VSOut) -> FSOut {
  let orthographic = frame.bondHDR.z > 0.5;
  var nEye : vec3f;
  var eyeHit : vec3f;

  if (orthographic) {
    let x = in.texcoord.x;
    let y = in.texcoord.y;
    let zz = 1.0 - x * x - y * y;
    if (zz <= 0.0) {
      discard;
    }
    let z = sqrt(zz);
    nEye = vec3f(x, y, z);
    eyeHit = in.eyeCenter;
    eyeHit.z += in.radius * z;
  } else {
    let rij = -in.eyeCenter;
    let vij = in.fragPos;
    let A = dot(vij, vij);
    let B = dot(rij, vij);
    let C = dot(rij, rij) - in.radius * in.radius;
    let argument = B * B - A * C;
    if (argument < 0.0) {
      discard;
    }
    let t = -C / (B - sqrt(argument));
    eyeHit = t * vij;
    nEye = normalize(eyeHit - in.eyeCenter);
  }

  let nWorld = eyeNormalToWorld(nEye);
  // Headlight: shade in eye space so lighting follows the camera
  let N = nEye;
  let L = normalize(frame.lightDir.xyz);
  let V = normalize(-eyeHit);
  let R = reflect(-L, N);
  let diff = max(dot(N, L), 0.0);
  let spec = pow(max(dot(R, V), 0.0), 4.0);
  let ambient = frame.ambient.xyz * in.color;
  var lit = ambient + in.color * diff * frame.lightDir.w + vec3f(1.0) * spec * frame.cameraPos.w;

  var ao = 1.0;
  if (aoParams.enabled != 0u) {
    let patchSize = aoParams.patchSize;
    let t1 = normalize(nWorld);
    let m2 = (
      vec2f(patchSize * (in.k1 + 0.5), patchSize * (in.k2 + 0.5)) +
      0.5 * (patchSize - 1.0) * textureCoordinateForSphereSurfacePosition(t1)
    ) * aoParams.invTextureSize;
    ao = textureSample(aoTexture, aoSampler, m2).r;
    ao = clamp(ao, 0.0, 1.0);
  }
  ao = select(1.0, ao, in.useAO >= 0.5);

  // Unit cell: a guide without a material of its own. As in iRASPA
  // (GUIDE_GEOMETRY_AMBIENT), a fixed 0.2 ambient plus full diffuse, whatever
  // the atoms' style asks for, so it does not wash out in the fancy style.
  let lambert = in.color * (0.2 + diff);
  var shaded = select(lambert, ao * lit, in.useAO >= 0.5);

  if (in.useAO >= 0.5 && aoParams.atomHDR != 0u) {
    shaded = 1.0 - exp2(-shaded * aoParams.atomHDRExposure);
  }

  var hsv = rgb2hsv(shaded);
  hsv.x = hsv.x * aoParams.atomHue;
  hsv.y = hsv.y * aoParams.atomSaturation;
  hsv.z = hsv.z * aoParams.atomValue;

  var out : FSOut;
  out.color = vec4f(hsv2rgb(hsv), 1.0);
  out.depth = depthFromEye(eyeHit);
  return out;
}
`;

export const BOND_SHADER_WGSL = /* wgsl */ `
${FRAME_UNIFORM_WGSL}

struct BondInstance {
  position1 : vec4f,
  position2 : vec4f,
  color1 : vec4f,
  color2 : vec4f,
  scale : vec4f,
}

@group(0) @binding(1) var<storage, read> bonds : array<BondInstance>;

struct VSOut {
  @builtin(position) position : vec4f,
  @location(0) color : vec3f,
  @location(1) normal : vec3f,
  @location(2) worldPos : vec3f,
  @location(3) @interpolate(flat) useAO : f32,
}

fn orthonormalBasis(dir : vec3f) -> mat3x3f {
  var d = normalize(dir);
  var helper = vec3f(0.0, 1.0, 0.0);
  if (abs(dot(d, helper)) > 0.99) {
    helper = vec3f(1.0, 0.0, 0.0);
  }
  let x = normalize(cross(d, helper));
  let z = cross(x, d);
  return mat3x3f(x, d, z);
}

@vertex
fn vs_main(
  @location(0) meshPos : vec3f,
  @location(1) meshNormal : vec3f,
  @builtin(instance_index) instanceIdx : u32,
) -> VSOut {
  let inst = bonds[instanceIdx];
  let p1 = inst.position1.xyz;
  let p2 = inst.position2.xyz;
  let axis = p2 - p1;
  let len = max(length(axis), 1e-6);
  let radius = inst.scale.x;
  let basis = orthonormalBasis(axis);
  let local = vec3f(meshPos.x * radius, meshPos.y * len, meshPos.z * radius);
  let world = p1 + basis * local;
  let nWorld = normalize(basis * vec3f(meshNormal.x, 0.0, meshNormal.z) + basis * vec3f(0.0, meshNormal.y, 0.0));

  var out : VSOut;
  out.position = frame.mvp * vec4f(world, 1.0);
  out.color = select(inst.color1.xyz, inst.color2.xyz, meshPos.y > 0.5);
  out.normal = nWorld;
  out.worldPos = world;
  out.useAO = inst.scale.w;
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  // Eye-space headlight (same convention as atom impostors)
  let N = normalize((frame.modelView * vec4f(in.normal, 0.0)).xyz);
  let eyePos = (frame.modelView * vec4f(in.worldPos, 1.0)).xyz;
  let L = normalize(frame.lightDir.xyz);
  let V = normalize(-eyePos);
  let R = reflect(-L, N);
  let diff = max(dot(N, L), 0.0);
  let spec = pow(max(dot(R, V), 0.0), 4.0);
  let ambient = frame.ambient.xyz * in.color;
  let lit = ambient + in.color * diff * frame.lightDir.w + vec3f(1.0) * spec * frame.cameraPos.w;
  // Unit-cell cylinders: iRASPA guide lighting (GUIDE_GEOMETRY_AMBIENT 0.2
  // plus full diffuse, no HDR), independent of the atoms' lighting.
  let lambert = in.color * (0.2 + diff);
  var shaded = select(lambert, lit, in.useAO >= 0.5);
  // iRASPA OpenGLInternalBondShader: HDR tone map
  if (in.useAO >= 0.5 && frame.bondHDR.x > 0.5) {
    shaded = 1.0 - exp2(-shaded * frame.bondHDR.y);
  }
  return vec4f(shaded, 1.0);
}
`;
