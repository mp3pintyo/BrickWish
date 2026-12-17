// The 3D scene. Everything on screen is a function of the state {u, build, intro, ...}; only fallen bricks remember anything.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { BRICK_H, PLATE_H, PIN_Y, FRAME, profile, cornerFaces, studCells, eachCell, readModel, layOut, loose, restingPlane } from './layout.js';

const GAP = 0.035, GRID = 22, TALL = 62;   // cells of the shading: studs, and plates
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const mix = (a, b, t) => a + (b - a) * t;
const smooth = t => t * t * (3 - 2 * t);
const out = t => 1 - (1 - t) ** 3;
const HIDDEN = new THREE.Matrix4().makeScale(0, 0, 0);
const UP = new THREE.Vector3(0, 1, 0);

// Where the camera stands at each stop: azimuth and elevation in degrees, and how much of the free area the subject fills.
const AZ = 42;
const SHOTS = [
  { az: AZ, el: 20, fill: 1.06, of: 'model' },    // 0 the finished model
  { az: AZ, el: 16, fill: 0.86, of: 'model' },   // 1 the 3D shape
  { az: AZ + 8, el: 24, fill: 0.95, of: 'model' }, // 2 made of bricks
  { az: AZ, el: 64, fill: 1.0, of: 'table' },    // 3 all parts on the table
  { az: AZ, el: 30, fill: 0.86, of: 'model' },   // 4 building
  { az: AZ - 14, el: 18, fill: 0.8, of: 'model' }, // 5 the test
];

const ni = g => (g.index ? g.toNonIndexed() : g);

// Flat faces, each a convex list of corners, counterclockwise from outside. `half3` says how far a point is from the edge of its
// face, (-1, distance, 0), for the seams; on a box it is half its size instead, and 99 where there are no seams.
function solid(faces, seams = true) {
  const pos = [], normal = [], half = [], sub = (p, q) => p.map((v, i) => v - q[i]);
  const cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  for (const f of faces) {
    const n = cross(sub(f[1], f[0]), sub(f[2], f[0])), size = Math.hypot(...n), mid = [0, 1, 2].map(i => f.reduce((s, p) => s + p[i], 0) / f.length);
    f.forEach((p, i) => {
      const q = f[(i + 1) % f.length], edge = sub(q, p), away = Math.hypot(...cross(edge, sub(mid, p))) / Math.hypot(...edge);
      pos.push(...mid, ...p, ...q);
      for (let k = 0; k < 3; k++) { normal.push(...n.map(v => v / size)); half.push(...(seams ? [-1, k ? 0 : away, 0] : [99, 99, 99])); }
    });
  }
  const g = new THREE.BufferGeometry();
  for (const [name, list] of Object.entries({ position: pos, normal, half3: half })) g.setAttribute(name, new THREE.Float32BufferAttribute(list, 3));
  return g;
}
// a side view pulled out to the width k, its middle at z
const prism = (side, k, z = 0) => [side.map(([x, y]) => [x, y, z + k / 2]), side.map(([x, y]) => [x, y, z - k / 2]).reverse(),
  ...side.map((p, i) => { const q = side[(i + 1) % side.length]; return [[...p, z + k / 2], [...p, z - k / 2], [...q, z - k / 2], [...q, z + k / 2]]; })];
const slab = (d, y0, y1, k, z = 0) => prism([[-d / 2, y0], [d / 2, y0], [d / 2, y1], [-d / 2, y1]], k, z);

const plain = (g, v = [99, 99, 99]) => {
  const n = g.attributes.position.count, a = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) a.set(v, i * 3);
  g.setAttribute('half3', new THREE.BufferAttribute(a, 3));
  g.deleteAttribute('uv');
  return g;
};

/** A part around its middle, see layout.js for its measures. */
function brickGeometry({ kind, a, c, t }) {
  const H = t * PLATE_H - GAP, top = H / 2, size = [a - GAP, H, c - GAP], all = [];
  if (kind === 'round') all.push(plain(ni(new THREE.CylinderGeometry(0.47, 0.47, H, 28))));
  else if (kind === 'corner') all.push(solid(cornerFaces(H, GAP / 2)).rotateY(Math.PI / 2));
  else if (kind === 'window') {
    const side = size[2] / 2 - FRAME / 2;
    all.push(solid([...slab(size[0], top - FRAME, top, size[2]), ...slab(size[0], -top, FRAME - top, size[2]),
      ...slab(size[0], FRAME - top, top - FRAME, FRAME, side), ...slab(size[0], FRAME - top, top - FRAME, FRAME, -side)], false));
  } else if (kind && kind !== 'pin') all.push(solid(prism(profile(kind, a, H, GAP / 2), size[2])));
  else all.push(plain(ni(new RoundedBoxGeometry(...size, 2, 0.06)), size.map(v => v / 2)));
  for (const [x, z] of studCells(kind, a, c)) {   // chamfered top, no bottom
    const s = ni(new THREE.LatheGeometry([[0.3, 0], [0.3, 0.16], [0.27, 0.2], [0, 0.2]].map(p => new THREE.Vector2(...p)), 20));
    all.push(plain(s.translate(x, top, z)));
  }
  if (kind === 'pin')                              // the axle stub that carries a wheel
    all.push(plain(ni(new THREE.CylinderGeometry(0.3, 0.3, 1.5, 20).rotateZ(Math.PI / 2)).translate(1.75 - GAP / 2, PIN_Y - t * PLATE_H / 2, 0)));
  return mergeGeometries(all);
}
const paneGeometry = ({ c, t }) => solid(slab(0.12, FRAME - (t * PLATE_H - GAP) / 2, (t * PLATE_H - GAP) / 2 - FRAME, c - GAP - 2 * FRAME), false);

// A wheel of radius r, its axis along Y and its outer side up; group 0 is the tyre, group 1 the rim.
function wheelGeometry(r) {
  const rim = 1.12, lathe = p => ni(new THREE.LatheGeometry(p.map(([a, b]) => new THREE.Vector2(a, b)).reverse(), 56));
  const half = [[rim - 0.1, 0.72], [rim + 0.08, 0.84], [r - 0.2, 0.85], [r - 0.05, 0.74], [r, 0.58], [r, 0.3], [r - 0.07, 0.27], [r - 0.07, 0.13], [r, 0.1]];
  return mergeGeometries([
    lathe([...half, ...half.map(([a, b]) => [a, -b]).reverse(), [rim - 0.1, 0.72]]),
    lathe([[0, 0.62], [0.3, 0.62], [0.34, 0.95], [0.46, 0.95], [0.5, 0.5], [0.92, 0.62], [1.0, 0.98], [rim, 0.98], [rim, -0.98], [1.0, -0.98], [0.5, -0.3], [0, -0.3]]),
  ], true);
}

const VERT_HEAD = /* glsl */`
attribute vec3 half3; attribute vec4 home; attribute vec2 extra;
varying vec3 vLocal, vHalf, vGrid, vGridN; varying vec3 vExtra;`;
const VERT_BODY = /* glsl */`
#include <begin_vertex>
vLocal = position; vHalf = half3;
{ float turns = floor(home.w / 2.0);                  // quarter turns * 2 + 1 if the brick stands in its place
  vec4 c = turns < 0.5 ? vec4(1, 0, 0, 1) : turns < 1.5 ? vec4(0, 1, -1, 0) : turns < 2.5 ? vec4(-1, 0, 0, -1) : vec4(0, -1, 1, 0);
  vGrid = home.xyz + vec3(c.x * position.x + c.y * position.z, position.y, c.z * position.x + c.w * position.z);
  vGridN = vec3(c.x * normal.x + c.y * normal.z, normal.y, c.z * normal.x + c.w * normal.z);
  vExtra = vec3(home.w - 2.0 * turns, extra); }`;
const FRAG_HEAD = /* glsl */`
precision highp sampler3D;
uniform sampler3D uFilled; uniform vec3 uOffset; uniform float uLoad;
varying vec3 vLocal, vHalf, vGrid, vGridN; varying vec3 vExtra;
float filled(vec3 p) { return texture(uFilled, vec3(p.x + uOffset.x, p.y / ${PLATE_H} + 1.0, p.z + uOffset.z) / vec3(${GRID}.0, ${TALL}.0, ${GRID}.0)).r; }
vec3 loadColor(float t) { t = sqrt(t); return t < 0.45 ? mix(vec3(0.87, 0.9, 0.92), vec3(0.08, 0.35, 0.63), t / 0.45) : mix(vec3(0.08, 0.35, 0.63), vec3(0.003, 0.028, 0.13), (t - 0.45) / 0.55); }`;
const FRAG_COLOR = /* glsl */`
#include <color_fragment>
diffuseColor.rgb = mix(diffuseColor.rgb, loadColor(vExtra.y), uLoad);
diffuseColor.rgb = mix(diffuseColor.rgb, vec3(1.0), vExtra.z);
float ao = 1.0;
{ vec3 d = vHalf - abs(vLocal);                       // distance to the edges of the face: a thin seam between bricks
  float edge = vHalf.x < 0.0 ? vHalf.y : max(min(d.x, d.y), min(max(d.x, d.y), d.z));
  float px = fwidth(vLocal.x) + fwidth(vLocal.y) + fwidth(vLocal.z);
  ao *= mix(0.62, 1.0, smoothstep(0.0, max(0.07, px * 0.7), edge));
  vec3 n = normalize(vGridN);                         // corners of the assembled model are darker
  float near = filled(vGrid + n * 0.9), far = filled(vGrid + n * 2.4);
  ao *= 1.0 - vExtra.x * (0.42 * near + 0.26 * far); }
diffuseColor.rgb *= ao;`;

export class Stage {
  constructor(canvas, { reduced = false } = {}) {
    this.canvas = canvas;
    this.reduced = reduced;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    r.toneMapping = THREE.NoToneMapping;           // the colours of the real bricks, untouched
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    this.scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(r);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.5;
    pmrem.dispose();
    this.camera = new THREE.PerspectiveCamera(24, 1, 1, 600);
    this.sun = new THREE.DirectionalLight('#fff4e2', 1.72);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 0.05; this.sun.shadow.radius = 5;
    this.scene.add(this.sun, this.sun.target, new THREE.HemisphereLight('#ffffff', '#9fb4c6', 0.5));

    const floor = new THREE.Mesh(new THREE.PlaneGeometry(900, 900).rotateX(-Math.PI / 2), new THREE.ShadowMaterial({ color: '#0b2233', opacity: 0.3 }));
    floor.receiveShadow = true;
    this.scene.add(floor);

    this.uniforms = { uFilled: { value: this.filledTexture() }, uOffset: { value: new THREE.Vector3() }, uLoad: { value: 0 } };
    this.material = new THREE.MeshStandardMaterial({ roughness: 0.26 });
    this.glass = new THREE.MeshStandardMaterial({ roughness: 0.08, transparent: true, opacity: 0.62, depthWrite: false });
    this.material.onBeforeCompile = this.glass.onBeforeCompile = s => {
      Object.assign(s.uniforms, this.uniforms);
      s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>\n${VERT_HEAD}`).replace('#include <begin_vertex>', VERT_BODY);
      s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\n${FRAG_HEAD}`).replace('#include <color_fragment>', FRAG_COLOR);
    };
    this.cut = { value: 0 };
    this.meshMaterial = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, side: THREE.DoubleSide });
    this.meshMaterial.onBeforeCompile = s => {
      s.uniforms.uCut = this.cut;
      s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying float vY;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvY = position.y;');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uCut; varying float vY;')
        .replace('#include <color_fragment>', '#include <color_fragment>\nif (vY < uCut) discard;');
    };
    this.clip = { value: 0 };                       // wheels are shown up to this height, while the shape turns into bricks
    this.wheelMaterials = [['#23262a', 0.8, THREE.DoubleSide], ['#c9ced2', 0.35, THREE.FrontSide]].map(([color, roughness, side]) => {
      const m = new THREE.MeshStandardMaterial({ color, roughness, side });
      m.onBeforeCompile = s => {
        s.uniforms.uClip = this.clip;
        s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying float vY;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvY = (instanceMatrix * vec4(position, 1.0)).y;');
        s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uClip; varying float vY;')
          .replace('#include <color_fragment>', '#include <color_fragment>\nif (vY > uClip) discard;');
      };
      return m;
    });
    this.geometries = new Map();
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.state = { u: 0, build: 0, load: 0, intro: 1, leave: 0, yaw: 0 };
    this.fallen = new Map();   // index of the brick or wheel -> body
    this.tilt = null;          // how a car stands that has lost wheels
    this.gone = new Set();
    this.hover = -1;
    this.region = { x: 0, y: 0, w: 1, h: 1 };
    this.m4 = new THREE.Matrix4(); this.pose = new THREE.Matrix4(); this.q2 = new THREE.Quaternion(); this.q = new THREE.Quaternion(); this.v = new THREE.Vector3(); this.s = new THREE.Vector3(1, 1, 1);
  }

  filledTexture() {
    const t = new THREE.Data3DTexture(new Uint8Array(GRID * TALL * GRID), GRID, TALL, GRID);
    t.format = THREE.RedFormat;
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.unpackAlignment = 1;
    return t;
  }

  // ------------------------------------------------------------------ model
  setModel(data, palette) {
    for (const m of this.group.children) { m.geometry.dispose(); if (m.isInstancedMesh) m.dispose(); }
    this.group.clear();
    this.rebuild(); this.hover = -1;
    const model = this.model = readModel(data, palette.findIndex(p => p[0].length > 7));
    this.maxLoad = Math.max(1, ...model.bricks.map(b => b.load));
    this.uniforms.uOffset.value.set(model.cx + 1, 0, 0);
    // texture axes: x, layer, and z running against the brick grid's y
    this.uniforms.uOffset.value.z = GRID / 2 + (model.cy % 1 ? 0.5 : 0);   // texel centres
    const types = new Map();
    for (const b of model.bricks) {
      const k = `${b.kind}|${b.a}x${b.c}x${b.t}|${b.glass}`;
      if (!types.has(k)) types.set(k, []);
      types.get(k).push(b);
    }
    this.instances = [];
    const c = new THREE.Color();
    this.colors = palette.map(p => new THREE.Color(p[0].slice(0, 7)));
    for (const [k, list] of types) {
      if (!this.geometries.has(k)) this.geometries.set(k, [brickGeometry(list[0]), ...(list[0].kind === 'window' ? [paneGeometry(list[0])] : [])]);
      const home = new THREE.InstancedBufferAttribute(new Float32Array(list.length * 4), 4);
      const extra = new THREE.InstancedBufferAttribute(new Float32Array(list.length * 2), 2);
      const [mesh, pane] = this.geometries.get(k).map((geometry, part) => {
        const g = geometry.clone(), glass = list[0].glass || part === 1;
        g.setAttribute('home', home); g.setAttribute('extra', extra);
        const m = new THREE.InstancedMesh(g, glass ? this.glass : this.material, list.length);
        m.castShadow = !glass; m.receiveShadow = true;
        m.frustumCulled = false;
        m.userData.list = list;
        list.forEach((b, n) => m.setColorAt(n, c.copy(this.colors[part ? palette.findIndex(p => p[0].length > 7) : b.color])));
        this.group.add(m);
        return m;
      });
      if (pane) pane.instanceMatrix = mesh.instanceMatrix;   // it moves with its frame
      list.forEach((b, n) => {
        b.quarter = Math.round(b.yaw / (Math.PI / 2) + 4) % 4;
        home.setXYZW(n, ...b.home, b.quarter * 2);
        extra.setXY(n, b.load / this.maxLoad, 0);
        this.instances[b.i] = { mesh, n };
      });
    }
    if (model.wheels.length) {
      const mesh = this.wheels = new THREE.InstancedMesh(wheelGeometry(model.wheels[0].r), this.wheelMaterials, model.wheels.length);
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      mesh.userData.list = model.wheels;
      this.group.add(mesh);
    } else this.wheels = null;
    this.addShape(data.mesh, model);
    this.filledKey = null;
    this.placeTable();
  }

  addShape(m, model) {
    const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
    const raw = new Uint16Array(bytes(m.v)), n = raw.length / 3, pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const [x, y, z] = [0, 1, 2].map(k => (raw[i * 3 + k] - 4096) / 2048);
      pos.set([x - model.cx, z * BRICK_H, model.cy - y], i * 3);
    }
    const rgb = new Uint8Array(bytes(m.c)), col = new Float32Array(n * 3), c = new THREE.Color();
    for (let i = 0; i < n; i++) { c.setRGB(rgb[i * 3] / 255, rgb[i * 3 + 1] / 255, rgb[i * 3 + 2] / 255, THREE.SRGBColorSpace); col.set([c.r, c.g, c.b], i * 3); }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.setIndex(new THREE.BufferAttribute(new Uint16Array(bytes(m.f)), 1));
    g.computeVertexNormals();
    this.shape = new THREE.Mesh(g, this.meshMaterial);
    this.shape.castShadow = this.shape.receiveShadow = true;
    this.shape.frustumCulled = false;
    this.group.add(this.shape);
  }

  // the parts lie behind the model, in rows that are level for the camera
  placeTable() {
    if (!this.model) return;
    const { w, h } = this.region;
    const aspect = clamp(w / h * Math.sin(SHOTS[3].el * Math.PI / 180), 0.5, 2.6);
    const t = this.table = layOut(this.model.items, aspect);
    const a = AZ * Math.PI / 180, [sx, , sz] = this.model.size;
    const right = [Math.cos(a), -Math.sin(a)], front = [Math.sin(a), Math.cos(a)];
    const back = Math.hypot(sx, sz) / 2 + 5 + t.d / 2;
    // beside the text, not under it: the left edge of the rows follows the left edge of the free area while building
    const s = this.shot(4, t), half = this.region.w / this.h * Math.tan(this.camera.fov / 2 * Math.PI / 180) * (s.dist + back * 0.4) * 0.94;
    const shift = this.w < this.h ? 0 : Math.max(0, t.w / 2 - half);
    t.center = [right[0] * shift - front[0] * back, right[1] * shift - front[1] * back];
    t.at = t.pos.map(([x, z]) => [t.center[0] + right[0] * x + front[0] * z, t.center[1] + right[1] * x + front[1] * z]);
    t.yaw = a;
  }

  // ------------------------------------------------------------------ view
  resize(w, h, region) {
    this.w = w; this.h = h; this.region = region;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.placeTable();
  }

  shot(i, t = this.table) {
    const s = SHOTS[i], tall = this.w < this.h, [sx, sy, sz] = this.model.size;
    const tan = Math.tan(this.camera.fov / 2 * Math.PI / 180), az = s.az * Math.PI / 180, el = s.el * Math.PI / 180;
    // half width and half height of the subject as the camera sees it
    const table = s.of === 'table';
    const halfW = table ? t.w / 2 + 1 : (sx * Math.cos(az) + sz * Math.sin(az)) / 2 + 0.4;
    const halfH = table ? t.d / 2 * Math.sin(el) + 1.5 : sy / 2 * Math.cos(el) + (sx * Math.sin(az) + sz * Math.cos(az)) / 2 * Math.sin(el);
    const { w, h } = this.region;
    const dist = Math.max(halfH / (tan * h / this.h), halfW / (tan * w / this.h)) / (s.fill * (tall ? 0.98 : 0.9)) + (table ? 0 : Math.hypot(sx, sz) / 10);
    return { az, el, dist, x: table ? t.center[0] : 0, y: table ? 0 : sy / 2, z: table ? t.center[1] : 0 };
  }

  frameCamera() {
    const { u, yaw } = this.state, i = Math.min(SHOTS.length - 2, Math.floor(u)), f = smooth(clamp(u - i));
    const a = this.shot(i), b = this.shot(i + 1), s = {};
    for (const k in a) s[k] = k === 'dist' ? Math.exp(mix(Math.log(a[k]), Math.log(b[k]), f)) : mix(a[k], b[k], f);
    const az = s.az + yaw;
    this.camera.position.set(s.x + Math.sin(az) * Math.cos(s.el) * s.dist, s.y + Math.sin(s.el) * s.dist, s.z + Math.cos(az) * Math.cos(s.el) * s.dist);
    this.camera.lookAt(s.x, s.y, s.z);
    const r = this.region;
    this.camera.setViewOffset(this.w, this.h, this.w / 2 - (r.x + r.w / 2), this.h / 2 - (r.y + r.h / 2), this.w, this.h);
    this.camera.updateMatrixWorld();
    const reach = Math.max(...this.model.size) * 0.95 + (u > 2 && u < 5 ? Math.max(this.table.w, this.table.d) * 0.6 + Math.hypot(...this.table.center) * 0.2 : 6);
    const c = this.sun.shadow.camera;
    this.sun.target.position.set(u > 2 && u < 5 ? this.table.center[0] / 2 : 0, 6, u > 2 && u < 5 ? this.table.center[1] / 2 : 0);
    this.sun.position.copy(this.sun.target.position).add(this.v.set(-18, 62, 34));
    if (c.right !== reach) { c.left = c.bottom = -reach; c.right = c.top = reach; c.near = 1; c.far = 190; c.updateProjectionMatrix(); }
  }

  // ------------------------------------------------------------------ bricks
  /** Which bricks stand in the model right now (drives the shading of corners). */
  fill(present, key) {
    if (key === this.filledKey) return;
    this.filledKey = key;
    const t = this.uniforms.uFilled.value, d = t.image.data.fill(0), { cy, bricks } = this.model;
    for (let i = 0; i < GRID; i++) for (let j = 0; j < GRID; j++) d[j * TALL * GRID + i] = 110;  // the table
    for (const b of bricks) if (present(b)) eachCell(b, (x, y, stud, tube, full) => {
      const k = Math.floor(cy - y - 0.5 + GRID / 2);
      if (k >= 0 && k < GRID) for (let z = 0; z < Math.round(b.t * full); z++) d[(k * TALL + b.z + z + 1) * GRID + x + 1] = b.kind === 'window' ? 150 : 255;
    });
    t.needsUpdate = true;
  }

  updateBricks() {
    const { u, build, intro, leave } = this.state, { bricks, layers, steps, wheels, ride } = this.model, N = bricks.length;
    const low = -ride / PLATE_H;                    // the ground, in plates
    const sweep = u <= 1 ? mix(layers + 4.5, low, clamp((u - 0.12) / 0.76)) : mix(low, layers + 4.5, clamp((u - 1.12) / 0.76));
    const spread = u > 2 && u < 4 ? clamp(u - 2) : 0, pos = build * (steps + 1.5);
    this.cut.value = sweep * PLATE_H;
    this.shape.visible = u > 0.02 && u < 1.98 && sweep < layers + 3 && intro >= 1 && leave === 0;
    // wheels come off first and go on last; the body stands on the table without them
    const wheelAway = k => u > 2 && u <= 3 ? clamp(spread / 0.4) : u > 3 && u < 5 ? (u >= 4 || build > 0 ? 1 - clamp((pos - (steps - 1) - k * 0.09) / 1.1) : 1) : 0;
    const lift = this.tilt ? 0 : ride * smooth(clamp((0.7 - wheelAway(0)) / 0.4));
    this.shape.position.y = lift;
    this.setPose(lift);
    this.clip.value = u < 2 ? sweep * PLATE_H + lift : 1e9;
    const yawT = this.table.yaw, key = u >= 3 && u < 5 ? `b${Math.floor(pos)}` : u > 2 && u < 3 ? `s${Math.round(spread * 12)}` : u < 2 ? `l${Math.ceil(sweep)}` : `all${this.gone.size}`;
    this.fill(u >= 3 && u < 5 ? b => b.step < pos - 0.6 : u > 2 && u < 3 ? b => spread < 0.06 + 0.5 * (N - b.i) / N : u < 2 ? b => b.z < sweep : b => !this.gone.has(b.i), key);

    for (const b of bricks) {
      const { mesh, n } = this.instances[b.i], body = this.fallen.get(b.i), home = mesh.geometry.attributes.home;
      let settled = 1, pale = b.i === this.hover ? 0.35 : 0;
      if (body && u > 4) {
        this.m4.compose(body.p, body.q, this.s);
        settled = 0;
      } else {
        let [x, y, z] = b.home, yaw = b.yaw, size = 1;
        y += lift;
        // 0 = in the model, 1 = on the table
        let away = 0, building = false;
        if (u > 2 && u <= 3) away = clamp((spread - 0.45 * (N - b.i) / N) / 0.5);
        else if (u > 3 && u < 5) {
          const within = (b.i - this.firstOfStep(b.step)) * 0.09;
          away = u >= 4 || build > 0 ? 1 - clamp((pos - b.step - within) / 1.1) : 1;
          building = true;
          // as in the printed guide: what is already built is paler than the new bricks
          if (u > 3.9) pale = Math.max(pale, 0.17 * clamp(pos - b.step - 1.5) * clamp((steps + 0.6 - pos) / 0.8));
        }
        if (away > 0) {
          const k = this.table.at[b.i], t = 1 - away;               // t: table -> model
          const go = smooth(clamp(t / 0.8)), land = clamp((t - 0.8) / 0.2);
          const over = b.fromBelow && building ? -1.1 : 2.4, hover = mix(b.half, y + over, go) + Math.sin(Math.PI * go) * (5 + b.z * 0.08);
          x = mix(k[0], x, go); z = mix(k[1], z, go);
          y = t < 0.8 ? hover : mix(y + over, y, land * land);
          yaw += Math.atan2(Math.sin(yawT + b.lie - yaw), Math.cos(yawT + b.lie - yaw)) * (1 - go);   // the shorter way round
          settled = t > 0.97 ? 1 : 0;
        } else if (u < 2) {
          const p = clamp((sweep - b.z) / 3);
          if (p === 0) size = 0; else { y += (1 - p) ** 2 * 1.6; size = mix(0.72, 1, out(p)); }
        }
        if (intro < 1) {
          const p = clamp((intro * 1.25 - b.i / N) / 0.25);
          if (p === 0) size = 0; else y += (1 - p) ** 2 * 16;
          if (p < 0.9) settled = 0;
        }
        if (leave > 0) { const p = clamp((leave * 1.5 - (1 - b.i / N) * 0.5)); y += p * p * 46; settled = 0; }
        if (size === 0) this.m4.copy(HIDDEN);
        else this.m4.compose(this.v.set(x, y, z), this.q.setFromAxisAngle(UP, yaw), this.s.set(size, size, size));
        this.s.set(1, 1, 1);
        if (this.tilt) this.m4.premultiply(this.pose);
      }
      mesh.setMatrixAt(n, this.m4);
      home.array[n * 4 + 3] = b.quarter * 2 + settled;
      mesh.geometry.attributes.extra.array[n * 2 + 1] = pale;
    }
    if (this.wheels) this.updateWheels(wheelAway, lift, u < 2 && sweep <= low + 0.01);
    for (const m of this.group.children) if (m.isInstancedMesh && m !== this.wheels) {
      m.instanceMatrix.needsUpdate = m.geometry.attributes.home.needsUpdate = m.geometry.attributes.extra.needsUpdate = true;
    }
  }

  updateWheels(wheelAway, lift, hidden) {
    const { u, intro, leave } = this.state, c = this.color ??= new THREE.Color();
    for (const w of this.model.wheels) {
      const body = this.fallen.get(w.i), on = this.q2.setFromUnitVectors(UP, this.v.set(...w.out));
      if (body && u > 4) this.m4.compose(body.p, body.q, this.s);
      else if (hidden) this.m4.copy(HIDDEN);
      else {
        let [x, y, z] = w.home, t = 1 - wheelAway(w.k);
        y += lift;
        this.q.copy(on);
        if (t < 1) {                                  // from the table to beside its pin, then onto it
          const k = this.table.at[w.i], go = smooth(clamp(t / 0.75)), off = 3 * (1 - smooth(clamp((t - 0.75) / 0.25)));
          x = mix(k[0], x + w.out[0] * off, go); z = mix(k[1], z + w.out[2] * off, go);
          y = mix(w.half, y, go) + Math.sin(Math.PI * go) * 5;
          this.q.identity().slerp(on, go);
        }
        if (intro < 1) y += (1 - clamp(intro / 0.2)) ** 2 * 16;   // the first to land and the last to leave
        if (leave > 0) y += clamp(leave * 1.5 - 0.5) ** 2 * 46;
        this.m4.compose(this.v.set(x, y, z), this.q, intro === 0 ? this.s.set(0, 0, 0) : this.s);
        this.s.set(1, 1, 1);
        if (this.tilt) this.m4.premultiply(this.pose);
      }
      this.wheels.setMatrixAt(w.k, this.m4);
      this.wheels.setColorAt(w.k, c.setScalar(w.i === this.hover ? 1.7 : 1));
    }
    this.wheels.instanceMatrix.needsUpdate = this.wheels.instanceColor.needsUpdate = true;
  }

  /** Where the standing part is: raised by its wheels, or leaning where one is missing. */
  setPose(lift) {
    const t = this.tilt;
    if (!t) { this.pose.makeTranslation(0, lift, 0); return; }
    this.pose.makeRotationFromQuaternion(this.q.setFromUnitVectors(UP, this.v.set(-t.a, 1, -t.b).normalize())).setPosition(0, t.c, 0);
  }

  firstOfStep(k) {
    if (this.stepStart?.model !== this.model) {
      const s = []; this.model.bricks.forEach(b => { s[b.step] ??= b.i; });
      this.stepStart = { model: this.model, s };
    }
    return this.stepStart.s[k];
  }

  /** Step shown to the reader: 0 before the first one, then 1..steps. */
  stepAt(build) { return clamp(Math.ceil(build * (this.model.steps + 1.5) - 0.02), 0, this.model.steps); }

  render() {
    if (!this.model) return;
    this.uniforms.uLoad.value = this.state.load;
    this.updateBricks();
    this.frameCamera();
    this.renderer.render(this.scene, this.camera);
  }

  // ------------------------------------------------------------------ the test: pull a brick
  pick(x, y) {
    const ray = this.ray ??= new THREE.Raycaster();
    const p = new THREE.Vector2(x / this.w * 2 - 1, 1 - y / this.h * 2);
    ray.setFromCamera(p, this.camera);
    for (const m of this.group.children) m.boundingSphere = null;   // the bricks have moved since the last time
    const hit = ray.intersectObjects(this.group.children.filter(m => m.isInstancedMesh))[0];
    if (!hit) return -1;
    const i = hit.object.userData.list[hit.instanceId].i;
    return this.gone.has(i) ? -1 : i;
  }

  release(i, kick, spin = 1) {
    const b = this.model.items[i];
    this.gone.add(i);
    const r = k => { const s = Math.sin((i + 1) * 127.1 + k * 311.7) * 43758.5453; return (s - Math.floor(s)) * 2 - 1; };
    this.fallen.set(i, {
      b, p: new THREE.Vector3(...b.home).applyMatrix4(this.pose), v: new THREE.Vector3(kick.x + r(1) * 2.4 * spin, kick.y, kick.z + r(2) * 2.4 * spin),
      q: b.out ? new THREE.Quaternion().setFromUnitVectors(UP, new THREE.Vector3(...b.out)) : new THREE.Quaternion().setFromAxisAngle(UP, b.yaw), w: new THREE.Vector3(r(3), r(4), r(5)).multiplyScalar(3.4 * spin),
      rest: false,
    });
  }

  /** Takes bricks or wheels out; everything that hangs on nothing afterwards comes down. Returns how many bricks fell. */
  pull(list) {
    for (const i of list) this.takeOut(i, list.length > 1 ? 1 : 0.5);
    const down = loose(this.model, this.gone);
    this.ground = null;                         // the standing part has changed
    for (const j of down) {
      const h = this.model.bricks[j].home;
      this.release(j, new THREE.Vector3(h[0], 0, h[2]).multiplyScalar(0.34).setY(0));
    }
    for (const w of this.model.wheels) if (this.gone.has(w.carrier) && !this.gone.has(w.i)) this.release(w.i, new THREE.Vector3(...w.out).multiplyScalar(22).setY(7), 0.4);
    const rest = this.model.wheels.length && this.gone.size ? restingPlane(this.model, this.gone) : null;
    if (rest) { this.tilt ??= { a: 0, b: 0, c: this.model.ride }; this.tilt.goal = rest; }
    return down.length;
  }

  takeOut(i, spin) {
    const b = this.model.items[i], side = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 2);
    const dir = new THREE.Vector3(b.home[0], 0, b.home[2]);
    if (b.out) { this.release(i, dir.set(...b.out).multiplyScalar(22).setY(7), 0.4); return; }   // off its pin
    if (dir.lengthSq() < 1) dir.copy(side).setY(0);
    dir.normalize().add(side.setY(0).normalize()).normalize().multiplyScalar(15);
    this.release(i, dir.setY(5), spin);
  }

  rebuild() { this.fallen.clear(); this.gone.clear(); this.ground = null; this.tilt = null; }

  /** Simple falling bodies: gravity, then they come to rest flat on whatever is under them, so that they make a heap.
   *  `ground` holds the height of the heap per stud. Returns false when all is still. */
  simulate(dt) {
    const G = 90, at = v => clamp(Math.floor(v + G / 2), 0, G - 1), flat = new THREE.Quaternion(), dq = new THREE.Quaternion();
    if (!this.ground) {
      this.ground = new Float32Array(G * G);
      for (const b of this.model.bricks) if (!this.gone.has(b.i)) this.raise(b.home[0], b.home[2], b.h, b.w, b.home[1] + b.half + this.model.ride);
      for (const o of this.fallen.values()) if (o.down) this.raise(o.p.x, o.p.z, o.b.short, o.b.short, o.y + o.b.half);
    }
    const height = (x, z) => this.ground[at(z) * G + at(x)];
    let moving = false;
    if (this.tilt) {
      const t = this.tilt, k = 1 - Math.exp(-9 * dt);
      for (const key of ['a', 'b', 'c']) { const d = t.goal[key] - t[key]; if (Math.abs(d) > 1e-3) { t[key] += d * k; moving = true; } else t[key] = t.goal[key]; }
    }
    for (const o of this.fallen.values()) {
      if (o.rest) continue;
      moving = true;
      if (!o.down) {
        o.v.y -= 62 * dt;
        o.p.addScaledVector(o.v, dt);
        o.q.premultiply(dq.setFromAxisAngle(this.v.copy(o.w).normalize(), o.w.length() * dt)).normalize();
        const top = height(o.p.x, o.p.z);
        if (o.v.y < 0 && o.p.y < top + o.b.half) {
          // too steep here: slide to the lowest side
          let best = null;
          for (const [dx, dz] of [[3, 0], [-3, 0], [0, 3], [0, -3], [2, 2], [-2, 2], [2, -2], [-2, -2]]) {
            const h = height(o.p.x + dx, o.p.z + dz);
            if (!best || h < best.h) best = { h, dx, dz };
          }
          if (top - best.h > BRICK_H * 1.6 && (o.slides = (o.slides || 0) + 1) < 9) {
            o.p.x += best.dx * 0.5; o.p.z += best.dz * 0.5; o.p.y = top + o.b.half;
            o.v.set(best.dx * 3, 3, best.dz * 3);
          } else {
            o.down = true; o.y = top + o.b.half; o.p.y = o.y; o.t = 0;
            const f = this.v.set(1, 0, 0).applyQuaternion(o.q), yaw = Math.atan2(-f.z, f.x), side = Math.abs(Math.cos(yaw)) > 0.7;
            this.raise(o.p.x, o.p.z, side ? o.b.a : o.b.c, side ? o.b.c : o.b.a, top + 2 * o.b.half);
          }
        }
      } else {                                                          // one small bounce, then flat
        o.t += dt;
        const f = this.v.set(1, 0, 0).applyQuaternion(o.q);
        flat.setFromAxisAngle(UP, Math.atan2(-f.z, f.x));
        o.q.slerp(flat, 1 - Math.exp(-13 * dt));
        o.p.y = o.y + Math.max(0, Math.sin(o.t * 14) * Math.exp(-o.t * 9)) * 0.9;
        if (o.t > 0.8) { o.p.y = o.y; o.q.copy(flat); o.rest = true; }
      }
    }
    return moving;
  }

  raise(x, z, w, d, top) {
    const G = 90;
    for (let i = Math.round(x - w / 2 + G / 2); i < Math.round(x + w / 2 + G / 2); i++) for (let j = Math.round(z - d / 2 + G / 2); j < Math.round(z + d / 2 + G / 2); j++)
      if (i >= 0 && j >= 0 && i < G && j < G) this.ground[j * G + i] = Math.max(this.ground[j * G + i], top);
  }
}
