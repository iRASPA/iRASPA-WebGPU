/**
 * iRASPA OpenGLEnergySurface-style isosurface shading:
 * Phong front/back, optional HDR, HSV, premultiplied alpha.
 */

export const ISO_SHADER_WGSL = /* wgsl */ `
struct FrameUniforms {
  mvp : mat4x4f,
  modelView : mat4x4f,
  lightDir : vec4f,
  ambient : vec4f,
  cameraPos : vec4f,
  // x = bondHDR, y = exposure, z = orthographic
  bondHDR : vec4f,
  projection : mat4x4f,
}

struct IsoUniforms {
  // columns = lattice vectors a,b,c; translation = movie origin (+ volume origin)
  cellMatrix : mat4x4f,
  ambientFront : vec4f,
  diffuseFront : vec4f,
  specularFront : vec4f,
  ambientBack : vec4f,
  diffuseBack : vec4f,
  specularBack : vec4f,
  // x=shininessFront, y=shininessBack, z=HDR (0/1), w=HDR exposure
  params : vec4f,
  // x=hue, y=saturation, z=value, w=opacity
  hsvOpacity : vec4f,
}

struct IsoInstance {
  // fractional replica translation (ri, rj, rk, 0)
  translation : vec4f,
}

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(0) @binding(1) var<uniform> iso : IsoUniforms;
@group(0) @binding(2) var<storage, read> instances : array<IsoInstance>;

struct VSOut {
  @builtin(position) position : vec4f,
  @location(0) normal : vec3f,
  @location(1) worldPos : vec3f,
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

@vertex
fn vs_main(
  @location(0) meshPos : vec3f,
  @location(1) meshNormal : vec3f,
  @builtin(instance_index) instanceIdx : u32,
) -> VSOut {
  let inst = instances[instanceIdx];
  let frac = meshPos + inst.translation.xyz;
  let world = (iso.cellMatrix * vec4f(frac, 1.0)).xyz;
  // Transform normal by inverse-transpose of upper 3x3 (orthogonal enough for cell)
  let N = normalize((iso.cellMatrix * vec4f(meshNormal, 0.0)).xyz);
  var out : VSOut;
  out.position = frame.mvp * vec4f(world, 1.0);
  out.normal = N;
  out.worldPos = world;
  return out;
}

@fragment
fn fs_main(in : VSOut, @builtin(front_facing) frontFacing : bool) -> @location(0) vec4f {
  // Eye-space headlight
  var N = normalize((frame.modelView * vec4f(in.normal, 0.0)).xyz);
  let eyePos = (frame.modelView * vec4f(in.worldPos, 1.0)).xyz;
  let L = normalize(frame.lightDir.xyz);
  let V = normalize(-eyePos);
  var ambient : vec3f;
  var diffuseCol : vec3f;
  var specularCol : vec3f;
  var shininess : f32;
  if (frontFacing) {
    ambient = iso.ambientFront.xyz;
    diffuseCol = iso.diffuseFront.xyz;
    specularCol = iso.specularFront.xyz;
    shininess = iso.params.x;
  } else {
    N = -N;
    ambient = iso.ambientBack.xyz;
    diffuseCol = iso.diffuseBack.xyz;
    specularCol = iso.specularBack.xyz;
    shininess = iso.params.y;
  }
  let R = reflect(-L, N);
  let diff = max(dot(N, L), 0.0);
  let spec = pow(max(dot(R, V), 0.0), shininess);
  var color = ambient + diffuseCol * diff + specularCol * spec;
  if (iso.params.z > 0.5) {
    color = 1.0 - exp2(-color * iso.params.w);
  }
  var hsv = rgb2hsv(color);
  hsv.x = hsv.x * iso.hsvOpacity.x;
  hsv.y = hsv.y * iso.hsvOpacity.y;
  hsv.z = hsv.z * iso.hsvOpacity.z;
  let rgb = hsv2rgb(hsv);
  let opacity = iso.hsvOpacity.w;
  // Premultiplied alpha (QT GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
  return vec4f(rgb * opacity, opacity);
}
`;
