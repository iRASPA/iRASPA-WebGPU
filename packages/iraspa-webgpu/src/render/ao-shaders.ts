/**
 * Ambient-occlusion shaders matching iRASPA-QT's object-space AO.
 *
 * Depth path matches OpenGLAmbientOcclusionShadowMapShader:
 *   - OpenGL-style ortho (NDC z ∈ [-1,1])
 *   - gl_FragDepth = 0.5*(z/w)+0.5  (center depth)
 *   - shadow bias matrix also applies 0.5*z+0.5
 *
 * Atlas patches are laid out top-left (WebGPU frag_y); display samples without V flip.
 */

export const AO_SHADOW_DEPTH_WGSL = /* wgsl */ `
struct ShadowUniforms {
  projectionMatrix : mat4x4f,
  viewMatrix : mat4x4f,
  shadowMatrix : mat4x4f,
  normalMatrix : mat4x4f,
}

struct AtomInstance {
  position : vec4f,
  color : vec4f,
  scale : vec4f,
}

@group(0) @binding(0) var<uniform> shadow : ShadowUniforms;
@group(0) @binding(1) var<storage, read> atoms : array<AtomInstance>;

struct VSOut {
  @builtin(position) position : vec4f,
  @location(0) texcoord : vec2f,
  @location(1) @interpolate(flat) centerDepth : f32,
}

@vertex
fn vs_main(
  @location(0) vertexPosition : vec2f,
  @builtin(instance_index) instanceIdx : u32,
) -> VSOut {
  let inst = atoms[instanceIdx];
  let radius = inst.scale.x;
  var eyePos = shadow.viewMatrix * vec4f(inst.position.xyz, 1.0);
  eyePos.x += radius * vertexPosition.x;
  eyePos.y += radius * vertexPosition.y;
  // iRASPA: depth from sphere *center* only (OpenGL NDC z)
  let centerClip = shadow.projectionMatrix * (shadow.viewMatrix * vec4f(inst.position.xyz, 1.0));
  var clip = shadow.projectionMatrix * eyePos;
  // WebGPU clips Z to [0,1]; OpenGL ortho gives [-1,1] — remap so near half is not clipped
  clip.z = 0.5 * clip.z + 0.5 * clip.w;
  var out : VSOut;
  out.position = clip;
  out.texcoord = vertexPosition;
  // Same remap as iRASPA gl_FragDepth = 0.5*(z/w)+0.5
  out.centerDepth = 0.5 * (centerClip.z / max(centerClip.w, 1e-6)) + 0.5;
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @builtin(frag_depth) f32 {
  let zz = 1.0 - in.texcoord.x * in.texcoord.x - in.texcoord.y * in.texcoord.y;
  if (zz <= 0.0) {
    discard;
  }
  return in.centerDepth;
}
`;

export const AO_ACCUMULATE_WGSL = /* wgsl */ `
struct ShadowUniforms {
  projectionMatrix : mat4x4f,
  viewMatrix : mat4x4f,
  shadowMatrix : mat4x4f,
  normalMatrix : mat4x4f,
}

struct AOAtlasUniforms {
  patchNumber : f32,
  patchSize : f32,
  invTextureSize : f32,
  weight : f32,
  depthBias : f32,
  shadowSize : f32,
  _pad1 : f32,
  _pad2 : f32,
}

struct AtomInstance {
  position : vec4f,
  color : vec4f,
  scale : vec4f,
}

@group(0) @binding(0) var<uniform> shadow : ShadowUniforms;
@group(0) @binding(1) var<uniform> atlas : AOAtlasUniforms;
@group(0) @binding(2) var<storage, read> atoms : array<AtomInstance>;
@group(0) @binding(3) var shadowMap : texture_depth_2d;
@group(0) @binding(4) var shadowSampler : sampler_comparison;

struct VSOut {
  @builtin(position) position : vec4f,
  @location(0) @interpolate(flat) atomCenter : vec3f,
  @location(1) @interpolate(flat) radius : f32,
  @location(2) @interpolate(flat) patchOrigin : vec2f,
}

fn coordinateFromTexturePosition(texturePosition : vec2f) -> vec3f {
  let absoluteTexturePosition = abs(texturePosition);
  let h = 1.0 - absoluteTexturePosition.x - absoluteTexturePosition.y;
  if (h >= 0.0) {
    return vec3f(texturePosition.x, texturePosition.y, h);
  }
  return vec3f(
    sign(texturePosition.x) * (1.0 - absoluteTexturePosition.y),
    sign(texturePosition.y) * (1.0 - absoluteTexturePosition.x),
    h,
  );
}

@vertex
fn vs_main(
  @location(0) vertexPosition : vec2f,
  @builtin(instance_index) iid : u32,
) -> VSOut {
  let inst = atoms[iid];
  let patchNumber = atlas.patchNumber;
  let patchSize = atlas.patchSize;
  let inv = atlas.invTextureSize;
  let k1 = f32(iid % u32(patchNumber));
  let k2 = f32(iid / u32(patchNumber));
  // WebGPU top-left: row k2=0 at frag_y≈0 (unlike OpenGL bottom-left)
  let px = k1 * patchSize;
  let py = k2 * patchSize;
  let x0 = 2.0 * px * inv - 1.0;
  let x1 = 2.0 * (px + patchSize) * inv - 1.0;
  let y0 = 1.0 - 2.0 * py * inv;
  let y1 = 1.0 - 2.0 * (py + patchSize) * inv;
  let ux = vertexPosition.x * 0.5 + 0.5;
  let uy = vertexPosition.y * 0.5 + 0.5;
  var out : VSOut;
  out.atomCenter = inst.position.xyz;
  out.radius = inst.scale.x;
  out.patchOrigin = vec2f(px, py);
  out.position = vec4f(mix(x0, x1, ux), mix(y0, y1, uy), 0.0, 1.0);
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  // iRASPA: local texel in patch → impostor UV in [-1,1] via /(patchSize-1)
  let patchSize = atlas.patchSize;
  let denom = max(patchSize - 1.0, 1.0);
  let local = in.position.xy - in.patchOrigin;
  let impostorUV = 2.0 * local / denom - 1.0;

  let imposterXYZ = normalize(coordinateFromTexturePosition(impostorUV));
  let pos = in.atomCenter + in.radius * imposterXYZ;

  // iRASPA uses w=1.0; normal matrix has no translation so equivalent to w=0
  let normal = shadow.normalMatrix * vec4f(imposterXYZ, 1.0);
  if (normal.z < 0.0) {
    discard;
  }

  // shadowMatrix already includes 0.5*z+0.5 (same as iRASPA textureProj)
  let shadowCoordinate = shadow.shadowMatrix * vec4f(pos, 1.0);
  let invW = 1.0 / shadowCoordinate.w;
  let uv = shadowCoordinate.xy * invW;
  let depthRef = shadowCoordinate.z * invW;
  // Keep compare-sampler live for layout:"auto" bind-group validity
  let _keep = textureSampleCompare(shadowMap, shadowSampler, vec2f(0.5, 0.5), 1.0);

  var visibility = 1.0;
  if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
    let shadowSize = atlas.shadowSize;
    let shadowSizeI = i32(shadowSize);
    let base = vec2i(
      i32(clamp(uv.x, 0.0, 0.999999) * shadowSize),
      i32(clamp(uv.y, 0.0, 0.999999) * shadowSize),
    );
    // Soften contact edges (3×3 PCF). QT uses nearest textureProj; WebGPU
    // center-depth + integer UV is harsher, so a small average helps.
    var sum = 0.0;
    for (var oy = -1; oy <= 1; oy++) {
      for (var ox = -1; ox <= 1; ox++) {
        let texel = clamp(
          base + vec2i(ox, oy),
          vec2i(0),
          vec2i(shadowSizeI - 1),
        );
        let stored = textureLoad(shadowMap, texel, 0);
        // Center depth already avoids self-shadow; tiny epsilon only
        sum += select(0.0, 1.0, (depthRef - atlas.depthBias) <= stored);
      }
    }
    visibility = sum / 9.0;
  }
  let ao = atlas.weight * max(normal.z, 0.0) * visibility + (_keep * 0.0);
  return vec4f(ao, ao, ao, 1.0);
}
`;

/**
 * Copies the accumulated occlusion (float) into the 8-bit atlas that is kept.
 * The atom shader clamps what it samples to [0,1], so storing it clamped as
 * r8unorm shows the same picture at half the memory of r16float.
 */
export const AO_STORE_WGSL = /* wgsl */ `
@group(0) @binding(0) var accumulated : texture_2d<f32>;

@vertex
fn vs_main(@location(0) quad : vec2f) -> @builtin(position) vec4f {
  return vec4f(quad, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position : vec4f) -> @location(0) vec4f {
  let value = textureLoad(accumulated, vec2i(position.xy), 0).r;
  return vec4f(clamp(value, 0.0, 1.0), 0.0, 0.0, 1.0);
}
`;
