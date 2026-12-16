// ---------------------------------------------------------------- WebGL2 brick renderer
// Bricks, studs, baseplate, shadow map, planar reflection, MSAA, bloom. The sky and the
// volumetric clouds come from the cloud-lab engine (lovisdotio/cloud-lab), rendered in a
// separate canvas and composited behind the scene as its README recommends.
const cv = document.getElementById('scene');
const gl = cv.getContext('webgl2', {antialias: false, alpha: false, depth: true, powerPreference: 'high-performance'});
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const Q = new URLSearchParams(location.search);
const qn = (k, d) => (Q.has(k) ? +Q.get(k) : d);

// Light presets: colours from cloud-lab's library (linear RGB), angles in degrees.
const LIGHTS = [
  {key: 'gold', hu: 'aranyóra', bearing: 56, elevation: 13,
    zenith: [.009, .061, .185], horizon: [.96, .69, .49], below: [.047, .121, .248],
    direct: [4.84, 2.27, .89], sky: [.24, .37, .65], bounce: [.089, .105, .152], halo: .92},
  {key: 'alpine', hu: 'magaslati nap', bearing: 73, elevation: 38,
    zenith: [.006, .062, .215], horizon: [.52, .89, 1.32], below: [.076, .22, .47],
    direct: [2.68, 2.53, 2.32], sky: [.32, .52, .83], bounce: [.13, .16, .23], halo: .32},
  {key: 'dawn', hu: 'hajnal', bearing: -54, elevation: 7,
    zenith: [.049, .135, .38], horizon: [1.35, .77, .62], below: [.167, .137, .29],
    direct: [3.45, 1.49, .93], sky: [.62, .52, .91], bounce: [.21, .147, .24], halo: .67},
];
let light = LIGHTS[0];

export function start(D, PAL, onModel) {
if (!gl) { document.getElementById('nogl').style.display = 'grid'; return null; }
const floatRT = !!gl.getExtension('EXT_color_buffer_float');
gl.getExtension('OES_texture_float_linear');
const HDR = floatRT ? gl.RGBA16F : gl.RGBA8;

// ---- math (column-major, right-handed)
const M = {
  persp(f, a, n, fr) { const t = 1 / Math.tan(f / 2), r = new Float32Array(16); r[0] = t / a; r[5] = t; r[10] = (fr + n) / (n - fr); r[11] = -1; r[14] = 2 * fr * n / (n - fr); return r; },
  ortho(l, r_, b, t, n, f) { const r = new Float32Array(16); r[0] = 2 / (r_ - l); r[5] = 2 / (t - b); r[10] = -2 / (f - n); r[12] = -(r_ + l) / (r_ - l); r[13] = -(t + b) / (t - b); r[14] = -(f + n) / (f - n); r[15] = 1; return r; },
  look(e, c, u) {
    const z = norm(sub(e, c)), x = norm(cross(u, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]);
  },
  mul(a, b) { const r = new Float32Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; r[i * 4 + j] = s; } return r; },
};
function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; }
const MIRROR = new Float32Array([1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const RAD = Math.PI / 180;
// cloud-lab looks along +Z with +X on the right; this camera has +X on the left, so x flips.
function sunDir(L, minElev = 0) {
  const b = L.bearing * RAD, e = Math.max(L.elevation, minElev) * RAD;
  return [-Math.sin(b) * Math.cos(e), Math.sin(e), Math.cos(b) * Math.cos(e)];
}

// ---- shaders
const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2DShadow;
`;
const COMMON = `
const float PI = 3.14159265;
uniform vec3 uSun; uniform vec3 uSunCol; uniform vec2 uTurn;
uniform vec3 uZen, uHor, uBelow, uFill, uBounce; uniform float uHalo;
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
vec3 rotY(vec3 v) { return vec3(uTurn.x * v.x + uTurn.y * v.z, v.y, -uTurn.y * v.x + uTurn.x * v.z); }
// the same soft horizon as cloud-lab's skyLight, without the vapour layer
vec3 sky(vec3 d) {
  float y = d.y + 0.047, fall = sqrt(0.0009 + y * y);
  vec3 high = mix(uZen, uHor, exp(-9.1 * fall)), low = mix(uBelow, uHor, exp(-6.5 * fall));
  vec3 c = mix(low, high, smoothstep(-0.09, 0.06, y));
  float a = max(0.0, 1.0 - dot(d, uSun));
  return c + uSunCol * uHalo * (0.028 * exp(-4.9 * a) + 0.152 * exp(-30.0 * a));
}
`;
const FSQ = HEAD + `out vec2 vUV; void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); vUV = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;

const BRICK_VS = HEAD + COMMON + `
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor;
layout(location=2) in vec3 iPos; layout(location=3) in vec3 iSize; layout(location=4) in vec3 iCol; layout(location=5) in float iT;
uniform mat4 uVP; uniform float uBuild; uniform float uStud;
out vec3 vW; out vec3 vN; out vec3 vCol; out vec3 vLoc; out vec3 vSize;
void main(){
  float k = clamp((uBuild - iT) / 0.5, 0.0, 1.0);
  if (k <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float e = 1.0 - pow(1.0 - k, 3.0);
  vec3 loc = uStud > 0.5 ? aPos * vec3(0.3, 0.17, 0.3) : aPos * iSize;
  vec3 w = iPos + loc; w.y += (1.0 - e) * 7.0;
  vW = rotY(w); vN = aNor; vCol = iCol; vLoc = loc; vSize = uStud > 0.5 ? vec3(0.0) : iSize;
  gl_Position = uVP * vec4(vW, 1.0);
}`;
const SHADOW_FS = HEAD + `out vec4 o; void main(){ o = vec4(1.0); }`;
const LIGHT = `
uniform sampler2DShadow uShadow; uniform mat4 uLVP; uniform vec2 uShTexel; uniform vec3 uCam;
const vec2 PD[12] = vec2[](vec2(-0.326,-0.406),vec2(-0.840,-0.074),vec2(-0.696,0.457),vec2(-0.203,0.621),vec2(0.962,-0.195),vec2(0.473,-0.480),
  vec2(0.519,0.767),vec2(0.185,-0.893),vec2(0.507,0.064),vec2(0.896,0.412),vec2(-0.322,-0.933),vec2(-0.792,-0.598));
float shadowAt(vec3 w, vec3 n, float rad) {
  vec4 l = uLVP * vec4(w + n * 0.05, 1.0); vec3 s = l.xyz / l.w * 0.5 + 0.5;
  if (s.x < 0.0 || s.x > 1.0 || s.y < 0.0 || s.y > 1.0) return 1.0;
  float a = ign(gl_FragCoord.xy) * 6.2832; mat2 R = mat2(cos(a), sin(a), -sin(a), cos(a));
  float acc = 0.0;
  for (int i = 0; i < 12; i++) acc += texture(uShadow, vec3(s.xy + R * PD[i] * uShTexel * rad, s.z - 0.0012));
  return acc / 12.0;
}
vec3 shade(vec3 base, vec3 n, vec3 w, float rough, float f0, float ao, float rad) {
  vec3 V = normalize(uCam - w), L = uSun, H = normalize(V + L);
  float NdL = max(dot(n, L), 0.0), NdV = max(dot(n, V), 1e-3), NdH = max(dot(n, H), 0.0), VdH = max(dot(V, H), 0.0);
  float a = rough * rough, a2 = a * a;
  float Dd = a2 / (PI * pow(NdH * NdH * (a2 - 1.0) + 1.0, 2.0));
  float kk = (rough + 1.0) * (rough + 1.0) / 8.0;
  float G = NdL / (NdL * (1.0 - kk) + kk) * NdV / (NdV * (1.0 - kk) + kk);
  float F = f0 + (1.0 - f0) * pow(1.0 - VdH, 5.0);
  float sh = NdL > 0.0 ? shadowAt(w, n, rad) : 0.0;
  vec3 direct = (base / PI * (1.0 - F) + Dd * G * F / (4.0 * NdL * NdV + 1e-4)) * uSunCol * NdL * sh;
  // skylight from above, cool bounce from the cloud deck below, warm wrap from the sun side
  vec3 irr = mix(uBounce, uFill, smoothstep(-0.6, 0.9, n.y)) * 1.6 + uSunCol * 0.035 * (0.5 + 0.5 * dot(n, L));
  float Fe = f0 + (1.0 - f0) * pow(1.0 - NdV, 5.0) / (1.0 + 3.0 * rough);
  vec3 env = sky(reflect(-V, n)) * Fe * (0.35 + 0.65 * sh) * ao;
  return direct + base * irr * ao + env;
}`;
const BRICK_FS = HEAD + COMMON + LIGHT + `
in vec3 vW; in vec3 vN; in vec3 vCol; in vec3 vLoc; in vec3 vSize; uniform float uStud; out vec4 o;
void main(){
  vec3 n = normalize(vN);
  float ao = 1.0;
  if (uStud < 0.5) {
    // bevelled edges: the normal bends towards the nearest edge of the face
    vec3 q = vLoc - vSize * 0.5, d = vSize * 0.5 - abs(q);
    vec3 an = abs(n);
    vec3 mask = an.x > 0.5 ? vec3(0, 1, 1) : an.y > 0.5 ? vec3(1, 0, 1) : vec3(1, 1, 0);
    vec3 dd = mix(vec3(9.0), d, mask);
    float m = min(dd.x, min(dd.y, dd.z));
    vec3 ax = dd.x == m ? vec3(1, 0, 0) : dd.y == m ? vec3(0, 1, 0) : vec3(0, 0, 1);
    float b = 1.0 - smoothstep(0.0, 0.07, m);
    n = normalize(n + ax * sign(q) * b * 0.9);
    ao = mix(1.0, 0.6, smoothstep(0.35, -0.9, n.y) * (1.0 - smoothstep(0.0, 1.4, vW.y)));
    ao *= mix(0.78, 1.0, smoothstep(0.0, 1.0, vW.y + 0.25));
  } else if (n.y < 0.5) ao = 0.85;
  n = rotY(n);
  o = vec4(shade(vCol, n, vW, 0.3, 0.045, ao, 1.6), 1.0);
}`;
const FLOOR_VS = HEAD + COMMON + `layout(location=0) in vec2 aP; uniform mat4 uVP; uniform float uPlate; out vec3 vW; out vec2 vL;
void main(){ vL = aP * uPlate; vW = rotY(vec3(vL.x, 0.0, vL.y)); gl_Position = uVP * vec4(vW, 1.0); }`;
const FLOOR_FS = HEAD + COMMON + LIGHT + `
in vec3 vW; in vec2 vL; uniform sampler2D uRefl; uniform vec2 uRes; uniform float uPlate; uniform vec3 uPlateCol; out vec4 o;
void main(){
  vec2 c = fract(vL) - 0.5; float r = length(c);
  float fw = length(fwidth(vL));
  float lodFade = 1.0 - smoothstep(0.18, 0.45, fw);
  float ring = smoothstep(0.24, 0.30, r) * (1.0 - smoothstep(0.30, 0.34, r));
  vec3 n = rotY(normalize(vec3(c.x / max(r, 1e-3) * ring * 0.9 * lodFade, 1.0, c.y / max(r, 1e-3) * ring * 0.9 * lodFade)));
  float ao = 1.0 - (smoothstep(0.30, 0.33, r) * (1.0 - smoothstep(0.33, 0.48, r))) * 0.35 * lodFade;
  float edge = uPlate - max(abs(vL.x), abs(vL.y));
  ao *= mix(0.75, 1.0, smoothstep(0.0, 0.3, edge));
  vec3 V = normalize(uCam - vW);
  vec3 col = shade(uPlateCol, n, vW, 0.24, 0.04, ao, 2.4);
  // planar reflection: the bricks mirrored about the plate, same projection, so screen positions match
  float NdV = max(dot(n, V), 0.0);
  float F = 0.04 + 0.96 * pow(1.0 - NdV, 5.0);
  vec2 suv = gl_FragCoord.xy / uRes + n.xz * 0.03;
  vec4 rf = textureLod(uRefl, suv, 2.0);
  col = mix(col, rf.rgb * ao, rf.a * mix(0.10, 0.7, F));
  o = vec4(col, 1.0);
}`;
const DOWN = HEAD + `in vec2 vUV; uniform sampler2D uSrc; uniform vec2 uTexel; uniform float uFirst; out vec4 o;
void main(){ vec2 t = uTexel;
  vec3 c = (texture(uSrc, vUV + t * vec2(-1,-1)).rgb + texture(uSrc, vUV + t * vec2(1,-1)).rgb + texture(uSrc, vUV + t * vec2(-1,1)).rgb + texture(uSrc, vUV + t * vec2(1,1)).rgb) * 0.25;
  if (uFirst > 0.5) { float l = max(c.r, max(c.g, c.b)); c *= smoothstep(1.4, 3.5, l); c = min(c, vec3(30.0)); }
  o = vec4(c, 1.0); }`;
const UP = HEAD + `in vec2 vUV; uniform sampler2D uSrc; uniform vec2 uTexel; out vec4 o;
void main(){ vec2 t = uTexel; vec3 c = texture(uSrc, vUV).rgb * 4.0;
  c += (texture(uSrc, vUV + vec2(t.x, 0)).rgb + texture(uSrc, vUV - vec2(t.x, 0)).rgb + texture(uSrc, vUV + vec2(0, t.y)).rgb + texture(uSrc, vUV - vec2(0, t.y)).rgb) * 2.0;
  c += texture(uSrc, vUV + t).rgb + texture(uSrc, vUV - t).rgb + texture(uSrc, vUV + vec2(t.x, -t.y)).rgb + texture(uSrc, vUV + vec2(-t.x, t.y)).rgb;
  o = vec4(c / 16.0, 1.0); }`;
const POST = HEAD + COMMON + `in vec2 vUV; uniform sampler2D uHdr; uniform sampler2D uBloom; uniform sampler2D uCloud;
uniform float uCloudMix; uniform float uTime; uniform mat4 uInvVP; out vec4 o;
// cloud-lab's display curve (includes the gamma), so the bricks and the clouds share one look
vec3 tm(vec3 c) { c = c * (1.32 * c + 0.159) / (c * (1.32 * c + 0.95) + 0.224); return pow(max(c, 0.0), vec3(0.48)); }
void main(){
  vec4 h = texture(uHdr, vUV);                        // premultiplied by MSAA coverage
  vec3 sc = h.a > 1e-3 ? h.rgb / h.a : vec3(0.0);
  vec4 a = uInvVP * vec4(vUV * 2.0 - 1.0, 1.0, 1.0), b = uInvVP * vec4(vUV * 2.0 - 1.0, -1.0, 1.0);
  vec3 bg = tm(sky(normalize(a.xyz / a.w - b.xyz / b.w)));
  bg = mix(bg, texture(uCloud, vUV).rgb, uCloudMix);
  vec3 c = mix(bg, tm(sc), h.a);
  vec3 bl = texture(uBloom, vUV).rgb * 0.08;
  c += tm(bl) * (1.0 - c) * 0.9;
  vec2 q = vUV - 0.5; c *= 1.0 - dot(q, q) * 0.3;
  c += (ign(gl_FragCoord.xy + fract(uTime * 7.0) * 113.0) - 0.5) / 180.0;
  o = vec4(c, 1.0); }`;

function compile(vs, fs) {
  const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    gl.attachShader(p, sh);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name.replace('[0]', '')] = gl.getUniformLocation(p, a.name); }
  return {p, u};
}
const P = {
  brick: compile(BRICK_VS, BRICK_FS), shadow: compile(BRICK_VS, SHADOW_FS), floor: compile(FLOOR_VS, FLOOR_FS),
  down: compile(FSQ, DOWN), up: compile(FSQ, UP), post: compile(FSQ, POST),
};

// ---- render targets
function tex2D(w, h, fmt, filter = gl.LINEAR, mips = false) {
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texStorage2D(gl.TEXTURE_2D, mips ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1, fmt, w, h);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}
function fbo(color, depth) {
  const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
  if (color) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, color, 0);
  if (depth) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
  return f;
}
const SH = 2048;
const shTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, shTex);
gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SH, SH);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
const shFbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, shFbo);
gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, shTex, 0);
const shColor = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, shColor); gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, SH, SH);
gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, shColor);
// cloud image from the cloud-lab canvas
const cloudTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, cloudTex);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

let RT = null;
function makeTargets(w, h) {
  if (RT) { for (const t of RT.tex) gl.deleteTexture(t); for (const r of RT.rb) gl.deleteRenderbuffer(r); for (const f of RT.fb) gl.deleteFramebuffer(f); }
  const R = {w, h, tex: [], rb: [], fb: []};
  const samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
  const msC = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, msC); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, HDR, w, h);
  const msD = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, msD); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.DEPTH_COMPONENT24, w, h);
  R.msFbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, R.msFbo);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, msC);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, msD);
  R.hdr = tex2D(w, h, HDR); R.hdrFbo = fbo(R.hdr);
  const rw = w >> 1, rh = h >> 1;
  R.refl = tex2D(rw, rh, HDR, gl.LINEAR, true);
  const rd = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, rd); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, rw, rh);
  R.reflFbo = fbo(R.refl, rd); R.rw = rw; R.rh = rh;
  R.bloom = [];
  let bw = w >> 1, bh = h >> 1;
  for (let i = 0; i < 6 && bw > 4 && bh > 4; i++, bw >>= 1, bh >>= 1) { const t = tex2D(bw, bh, HDR); R.bloom.push({t, f: fbo(t), w: bw, h: bh}); R.tex.push(t); }
  R.tex.push(R.hdr, R.refl); R.rb.push(msC, msD, rd); R.fb.push(R.msFbo, R.hdrFbo, R.reflFbo, ...R.bloom.map(b => b.f));
  RT = R;
}

// ---- geometry
function boxGeo() {
  const P = [], N = [], I = [];
  const faces = [[[1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]], [[-1, 0, 0], [[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0]]],
    [[0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]], [[0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]],
    [[0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]], [[0, 0, -1], [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]]]];
  for (const [n, vs] of faces) { const o = P.length / 3; for (const v of vs) { P.push(...v); N.push(...n); } I.push(o, o + 1, o + 2, o, o + 2, o + 3); }
  return {P, N, I};
}
function studGeo(seg = 20) {
  const P = [], N = [], I = [];
  for (let i = 0; i <= seg; i++) {
    const a = i / seg * Math.PI * 2, x = Math.cos(a), z = Math.sin(a);
    P.push(x, 0, z, x, 1, z); N.push(x, 0, z, x, 0, z);
  }
  for (let i = 0; i < seg; i++) { const k = i * 2; I.push(k, k + 1, k + 3, k, k + 3, k + 2); }
  const c = P.length / 3; P.push(0, 1, 0); N.push(0, 1, 0);
  for (let i = 0; i <= seg; i++) { const a = i / seg * Math.PI * 2; P.push(Math.cos(a) * 0.999, 1, Math.sin(a) * 0.999); N.push(0, 1, 0); }
  for (let i = 0; i < seg; i++) I.push(c, c + 2 + i, c + 1 + i);
  return {P, N, I};
}
function meshVAO(g) {
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(g.P), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(g.N), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
  const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(g.I), gl.STATIC_DRAW);
  const inst = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, inst);
  for (const [loc, size, off] of [[2, 3, 0], [3, 3, 12], [4, 3, 24], [5, 1, 36]]) {
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, off); gl.vertexAttribDivisor(loc, 1);
  }
  gl.bindVertexArray(null);
  return {vao, inst, count: g.I.length, n: 0};
}
const box = meshVAO(boxGeo()), stud = meshVAO(studGeo()), plateBox = meshVAO(boxGeo());
const floorVAO = gl.createVertexArray(); gl.bindVertexArray(floorVAO);
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
gl.bindVertexArray(null);
const emptyVAO = gl.createVertexArray();

// ---- model -> instances
const lin = hex => [1, 3, 5].map(i => Math.pow(parseInt(hex.slice(i, i + 2), 16) / 255, 2.2));
const PLATE_COL = lin('#a0a5a9');
let scene = {r: 12, h: 10, dur: 5, plate: 16};
let buildStart = 0;
function load(i) {
  const b = D.models[i].b;
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, z1 = 0;
  for (const [h, w, x, y, z] of b) { x0 = Math.min(x0, x); x1 = Math.max(x1, x + h); y0 = Math.min(y0, y); y1 = Math.max(y1, y + w); z1 = Math.max(z1, z + 1); }
  const cx = Math.floor((x0 + x1) / 2), cy = Math.floor((y0 + y1) / 2);
  const occ = new Set();
  for (const [h, w, x, y, z] of b) for (let a = 0; a < h; a++) for (let j = 0; j < w; j++) occ.add(`${x + a},${y + j},${z}`);
  const n = b.length, dur = reduce ? 0 : Math.min(8, Math.max(3.5, n * 0.017));
  const bi = [], si = [];
  b.forEach(([h, w, x, y, z, c], k) => {
    const col = lin(PAL[c]?.hex ?? '#a0a5a9'), t = n > 1 ? k / (n - 1) * dur : 0, g = 0.012;
    bi.push(x - cx + g, z * 1.2, cy - y - w + g, h - 2 * g, 1.2 - g, w - 2 * g, ...col, t);
    for (let a = 0; a < h; a++) for (let e = 0; e < w; e++) if (!occ.has(`${x + a},${y + e},${z + 1}`))
      si.push(x - cx + a + 0.5, (z + 1) * 1.2 - g, cy - y - e - 0.5, 1, 1, 1, ...col, t);
  });
  for (const [o, d] of [[box, bi], [stud, si]]) { gl.bindBuffer(gl.ARRAY_BUFFER, o.inst); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(d), gl.STATIC_DRAW); o.n = d.length / 10; }
  const r = Math.max(x1 - x0, y1 - y0) / 2;
  const plate = Math.max(10, Math.ceil(r + 3));
  scene = {r, h: z1 * 1.2, dur, plate};
  gl.bindBuffer(gl.ARRAY_BUFFER, plateBox.inst);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-plate, -0.9, -plate, 2 * plate, 0.898, 2 * plate, ...PLATE_COL, -10]), gl.STATIC_DRAW);
  plateBox.n = 1;
  buildStart = performance.now() / 1000;
  onModel(i);
}

// ---- interaction: the model turns on its plate, the camera stays put (so the clouds can converge)
let turn = 2.3, el = qn('el', 0.2), spin = !reduce, drag = null;
cv.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: e.clientY, turn, el}; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => { if (!drag) return; turn = drag.turn + (e.clientX - drag.x) * 0.008; el = Math.min(0.55, Math.max(0.04, drag.el + (e.clientY - drag.y) * 0.003)); });
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('pointercancel', () => { drag = null; });

// ---- cloud-lab (loaded on demand; the brick scene runs on the analytic sky until it is ready)
const cloudCv = document.createElement('canvas');
let CL = null, clouds = null, cloudMix = 0, cloudScale = 0.75, slow = 0;
import('./engine/index.mjs').then(async m => { CL = m; clouds = await m.createCloudRenderer(cloudCv); })
  .catch(e => console.warn('cloud-lab unavailable:', e.message));
function cloudCamera(aspect, fovDeg) {
  const C = CL.clouds.cumulus;
  const d = C.distance * qn('cd', 0.8) * Math.pow(Math.max(1, 1.53 / aspect), 0.68);
  const pitch = qn('cp', 0.11) - el * 0.35;
  const f = CL.direction(0, pitch);
  const tgt = [C.focus[0] + qn('cx', 0), C.focus[1] + qn('cy', -1.9), C.focus[2]];
  return {position: tgt.map((v, i) => v - d * f[i]), yaw: 0, pitch, fov: fovDeg};
}

// ---- frame
let visible = true, lastT = performance.now() / 1000, W = 0, H = 0;
new IntersectionObserver(es => { visible = es[0].isIntersecting; }).observe(cv);
function fsq() { gl.bindVertexArray(emptyVAO); gl.drawArrays(gl.TRIANGLES, 0, 3); }
let SUN = sunDir(light, 30), SUNCOL = light.direct;
function common(prog) {
  const u = prog.u;
  gl.uniform3fv(u.uSun, SUN); gl.uniform3fv(u.uSunCol, SUNCOL);
  if (u.uTurn) gl.uniform2f(u.uTurn, Math.cos(turn), Math.sin(turn));
  if (u.uZen) {
    gl.uniform3fv(u.uZen, light.zenith); gl.uniform3fv(u.uHor, light.horizon); gl.uniform3fv(u.uBelow, light.below);
    gl.uniform3fv(u.uFill, light.sky); gl.uniform3fv(u.uBounce, light.bounce); gl.uniform1f(u.uHalo, light.halo);
  }
}
function drawSet(prog, vp, lvp, cam, build, sets, lit) {
  gl.useProgram(prog.p); const u = prog.u;
  common(prog);
  gl.uniformMatrix4fv(u.uVP, false, vp); gl.uniform1f(u.uBuild, build);
  if (lit) {
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, shTex); gl.uniform1i(u.uShadow, 1);
    gl.uniformMatrix4fv(u.uLVP, false, lvp); gl.uniform2f(u.uShTexel, 1 / SH, 1 / SH); gl.uniform3fv(u.uCam, cam);
  }
  for (const [o, s] of sets) {
    if (!o.n) continue;
    gl.uniform1f(u.uStud, s); gl.bindVertexArray(o.vao);
    gl.drawElementsInstanced(gl.TRIANGLES, o.count, gl.UNSIGNED_SHORT, 0, o.n);
  }
}
const MODEL = [[box, 0], [stud, 1]];
function frame() {
  requestAnimationFrame(frame);
  const now = performance.now() / 1000, dt = Math.min(0.1, now - lastT); lastT = now;
  if (!visible) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const w = Math.max(2, Math.round(cv.clientWidth * dpr)), h = Math.max(2, Math.round(cv.clientHeight * dpr));
  if (w !== W || h !== H) { W = w; H = h; cv.width = w; cv.height = h; makeTargets(w, h); }
  if (spin && !drag) turn += dt * 0.16;
  const build = reduce ? 1e3 : now - buildStart;

  const FOV = 0.86;
  const dist = Math.max(30, (scene.r * 2.2 + scene.h * 1.1) * 1.25);
  const tgt = [0, scene.h * 0.5, 0];
  const cam = [0, tgt[1] + Math.sin(el) * dist, -Math.cos(el) * dist];
  const vp = M.mul(M.persp(FOV, W / H, 0.5, 600), M.look(cam, tgt, [0, 1, 0]));
  const ivp = invert(vp);
  const ext = scene.plate * 1.45 + 2;
  const lvp = M.mul(M.ortho(-ext, ext, -ext, ext, 10, 200), M.look(SUN.map(v => v * 90), [0, scene.h * 0.3, 0], [0, 1, 0]));

  // clouds: adaptive resolution, temporal accumulation while the view holds still
  if (clouds) {
    const sc = cloudScale * Math.min(1, Math.sqrt(0.55e6 / (W * H)));
    const cw = Math.max(64, Math.round(W * sc)), ch = Math.max(64, Math.round(H * sc));
    if (cloudCv.width !== cw || cloudCv.height !== ch) { cloudCv.width = cw; cloudCv.height = ch; }
    const state = CL.scene({cloud: 'cumulus', lighting: light.key, seed: qn('seed', 18), bearing: light.bearing, elevation: light.elevation});
    clouds.draw(state, cloudCamera(cw / ch, FOV / RAD), reduce ? 0 : now * 0.6, {quality: 1, accumulate: true, history: 0.9});
    gl.bindTexture(gl.TEXTURE_2D, cloudTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, cloudCv);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    cloudMix = Math.min(1, cloudMix + dt * 0.7);
    // a slow GPU gets fewer cloud pixels instead of a slow page
    slow = dt > 1 / 38 ? slow + dt : Math.max(0, slow - dt * 0.5);
    if (slow > 1.2 && cloudScale > 0.36) { cloudScale *= 0.8; slow = 0; }
  }

  gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); gl.frontFace(gl.CCW);
  // 1. shadow map (bricks only; the plate cannot shadow itself)
  gl.bindFramebuffer(gl.FRAMEBUFFER, shFbo); gl.viewport(0, 0, SH, SH);
  gl.clear(gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 3.0);
  drawSet(P.shadow, lvp, lvp, cam, build, MODEL, false);
  gl.disable(gl.POLYGON_OFFSET_FILL);
  // 2. planar reflection of the bricks, mirrored about the plate surface
  gl.bindFramebuffer(gl.FRAMEBUFFER, RT.reflFbo); gl.viewport(0, 0, RT.rw, RT.rh);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.frontFace(gl.CW);
  drawSet(P.brick, M.mul(vp, MIRROR), lvp, cam, build, MODEL, true);
  gl.frontFace(gl.CCW);
  gl.bindTexture(gl.TEXTURE_2D, RT.refl); gl.generateMipmap(gl.TEXTURE_2D);
  // 3. main pass into the multisampled HDR target; alpha marks scene coverage
  gl.bindFramebuffer(gl.FRAMEBUFFER, RT.msFbo); gl.viewport(0, 0, W, H);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  drawSet(P.brick, vp, lvp, cam, build, [[plateBox, 0], ...MODEL], true);
  gl.useProgram(P.floor.p); common(P.floor);
  const fu = P.floor.u;
  gl.uniformMatrix4fv(fu.uVP, false, vp); gl.uniform3fv(fu.uCam, cam);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, shTex); gl.uniform1i(fu.uShadow, 1);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, RT.refl); gl.uniform1i(fu.uRefl, 2);
  gl.uniformMatrix4fv(fu.uLVP, false, lvp); gl.uniform2f(fu.uShTexel, 1 / SH, 1 / SH);
  gl.uniform2f(fu.uRes, W, H); gl.uniform1f(fu.uPlate, scene.plate); gl.uniform3fv(fu.uPlateCol, PLATE_COL);
  gl.disable(gl.CULL_FACE); gl.bindVertexArray(floorVAO); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.enable(gl.CULL_FACE);
  // 4. resolve MSAA
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, RT.msFbo); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, RT.hdrFbo);
  gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  // 5. bloom: downsample chain, then tent upsample with additive blending
  gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
  let src = RT.hdr, sw = W, sh2 = H;
  gl.useProgram(P.down.p);
  RT.bloom.forEach((b, i) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, b.f); gl.viewport(0, 0, b.w, b.h);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src); gl.uniform1i(P.down.u.uSrc, 0);
    gl.uniform2f(P.down.u.uTexel, 0.5 / sw, 0.5 / sh2); gl.uniform1f(P.down.u.uFirst, i === 0 ? 1 : 0); fsq();
    src = b.t; sw = b.w; sh2 = b.h;
  });
  gl.useProgram(P.up.p); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
  for (let i = RT.bloom.length - 1; i > 0; i--) {
    const s = RT.bloom[i], d = RT.bloom[i - 1];
    gl.bindFramebuffer(gl.FRAMEBUFFER, d.f); gl.viewport(0, 0, d.w, d.h);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, s.t); gl.uniform1i(P.up.u.uSrc, 0);
    gl.uniform2f(P.up.u.uTexel, 1 / s.w, 1 / s.h); fsq();
  }
  gl.disable(gl.BLEND);
  // 6. composite over the clouds and tone map to the canvas
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H);
  gl.useProgram(P.post.p); common(P.post);
  const pu = P.post.u;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, RT.hdr); gl.uniform1i(pu.uHdr, 0);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, RT.bloom[0].t); gl.uniform1i(pu.uBloom, 1);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, cloudTex); gl.uniform1i(pu.uCloud, 2);
  gl.uniform1f(pu.uCloudMix, cloudMix); gl.uniform1f(pu.uTime, now); gl.uniformMatrix4fv(pu.uInvVP, false, ivp);
  fsq();
}
function invert(a) {
  const r = new Float32Array(16);
  const b00 = a[0] * a[5] - a[1] * a[4], b01 = a[0] * a[6] - a[2] * a[4], b02 = a[0] * a[7] - a[3] * a[4], b03 = a[1] * a[6] - a[2] * a[5],
    b04 = a[1] * a[7] - a[3] * a[5], b05 = a[2] * a[7] - a[3] * a[6], b06 = a[8] * a[13] - a[9] * a[12], b07 = a[8] * a[14] - a[10] * a[12],
    b08 = a[8] * a[15] - a[11] * a[12], b09 = a[9] * a[14] - a[10] * a[13], b10 = a[9] * a[15] - a[11] * a[13], b11 = a[10] * a[15] - a[11] * a[14];
  const d = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  r[0] = (a[5] * b11 - a[6] * b10 + a[7] * b09) * d; r[1] = (a[2] * b10 - a[1] * b11 - a[3] * b09) * d; r[2] = (a[13] * b05 - a[14] * b04 + a[15] * b03) * d; r[3] = (a[10] * b04 - a[9] * b05 - a[11] * b03) * d;
  r[4] = (a[6] * b08 - a[4] * b11 - a[7] * b07) * d; r[5] = (a[0] * b11 - a[2] * b08 + a[3] * b07) * d; r[6] = (a[14] * b02 - a[12] * b05 - a[15] * b01) * d; r[7] = (a[8] * b05 - a[10] * b02 + a[11] * b01) * d;
  r[8] = (a[4] * b10 - a[5] * b08 + a[7] * b06) * d; r[9] = (a[1] * b08 - a[0] * b10 - a[3] * b06) * d; r[10] = (a[12] * b04 - a[13] * b02 + a[15] * b00) * d; r[11] = (a[9] * b02 - a[8] * b04 - a[11] * b00) * d;
  r[12] = (a[5] * b07 - a[4] * b09 - a[6] * b06) * d; r[13] = (a[0] * b09 - a[1] * b07 + a[2] * b06) * d; r[14] = (a[13] * b01 - a[12] * b03 - a[14] * b00) * d; r[15] = (a[8] * b03 - a[9] * b01 + a[10] * b00) * d;
  return r;
}
function setLight(i) {
  light = LIGHTS[i]; SUN = sunDir(light, 30); SUNCOL = light.direct;
  if (cloudMix > 0) cloudMix = 0.35;   // a quick cross-fade while the new light converges
}
setLight(LIGHTS.findIndex(l => l.key === (Q.get('light') || 'gold')) >= 0 ? LIGHTS.findIndex(l => l.key === (Q.get('light') || 'gold')) : 0);
requestAnimationFrame(frame);
return {
  load, LIGHTS,
  rebuild() { buildStart = performance.now() / 1000; },
  setSpin(v) { spin = v; }, get spin() { return spin; },
  setLight, get lightIndex() { return LIGHTS.indexOf(light); },
};
}
