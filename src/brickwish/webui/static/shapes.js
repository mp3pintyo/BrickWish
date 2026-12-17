// Geometry and icons of the parts, shared by the viewer (app.js) and the building guide (guide.html).
// A brick is [h, w, x, y, z, colour, t]: footprint in studs, place, CSS colour (glass: with opacity, #rrggbbaa) and height; z
// and t count plates, a third of a brick. Its shape comes separately: null for a brick or plate, or one of the names
// explained in brickwish/data/parts.py; the direction at its end is in brick coordinates (x along h -> three X, y along w -> three Z).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/BufferGeometryUtils.js';
import { t as text } from './i18n.js';

export const PLATE_H = 0.4;   // height of a plate in stud pitches (3.2 mm / 8 mm); a brick has three times that
const GAP = 0.04;
const LIP = 0.2;              // vertical edge left at the low end of a slope (4 LDU)
export const GLASS = '#aeefec99';   // of windows

export const isGlass = color => (color || '').length === 9;
export const solid = color => (color || '').slice(0, 7);

// mergeGeometries needs the same attributes everywhere, and all indexed or all not
function ni(g) {
  g = g.index ? g.toNonIndexed() : g;
  g.deleteAttribute('uv');
  return g;
}

function stud(x, z, top) {
  const s = ni(new THREE.CylinderGeometry(0.3, 0.3, 0.17, 18));
  s.translate(x, top + 0.085, z);
  return s;
}

export function shapeKind(shape) {
  if (!shape) return '';
  return shape === 'round' ? 'round' : shape.slice(0, -2);
}

// Side view of a part that goes down towards +X: `d` deep, `H` high, centred. A box for everything that is not a slope.
function profile(kind, d, H, g = 0) {
  const l = -d / 2 + g, r = d / 2 - g, b = -H / 2, t = H / 2;
  if (kind === 'inv') return [[l, b], [0, b], [r, t - LIP], [r, t], [l, t]];
  if (kind === 'ridge') return [[l, b], [r, b], [r, b + LIP], [0, t], [l, b + LIP]];
  if (kind.startsWith('slope')) return [[l, b], [r, b], [r, b + LIP], [-d / 2 + 1, t], [l, t]];
  return [[l, b], [r, b], [r, t], [l, t]];
}

// which cells of the canonical part (i along X, j along Z) have studs
function studCells(kind, d, k) {
  const cells = [];
  for (let i = 0; i < d; i++) for (let j = 0; j < k; j++) {
    if (kind === 'ridge' || (kind.startsWith('slope') && i) || (kind === 'corner' && i + j)) continue;
    cells.push([i + 0.5 - d / 2, j + 0.5 - k / 2]);
  }
  return cells;
}

function slopeBody(kind, d, k, H) {
  const shape = new THREE.Shape(profile(kind, d, H, GAP / 2).map(([x, y]) => new THREE.Vector2(x, y)));
  const geo = new THREE.ExtrudeGeometry(shape, { depth: k - GAP, bevelEnabled: false });
  geo.translate(0, 0, -(k - GAP) / 2);
  return ni(geo);
}

// Outer corner of a roof, going down towards +X and +Z. Faces as lists of corners, seen from outside counterclockwise.
function cornerFaces(H, g = 0) {
  const e = 1 - g, b = -H / 2, l = b + LIP, t = H / 2;
  return [
    [[-e, t, -e], [-e, t, 0], [0, t, 0], [0, t, -e]],
    [[0, t, -e], [0, t, 0], [e, l, e], [e, l, -e]],
    [[0, t, 0], [-e, t, 0], [-e, l, e], [e, l, e]],
    [[e, l, -e], [e, l, e], [e, b, e], [e, b, -e]],
    [[e, l, e], [-e, l, e], [-e, b, e], [e, b, e]],
    [[-e, t, 0], [-e, t, -e], [-e, b, -e], [-e, b, e], [-e, l, e]],
    [[-e, t, -e], [0, t, -e], [e, l, -e], [e, b, -e], [-e, b, -e]],
    [[-e, b, -e], [e, b, -e], [e, b, e], [-e, b, e]],
  ];
}

function cornerBody(H) {
  const at = cornerFaces(H, GAP / 2).flatMap(f => f.slice(2).flatMap((p, i) => [f[0], f[i + 1], p]));
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(at.flat(), 3));
  geo.computeVertexNormals();
  return geo;
}

const FRAME = 0.16;   // width of the window frame
function windowFrame(k, H) {
  const bar = (dz, dy, z, y) => {
    const g = ni(new THREE.BoxGeometry(1 - GAP, dy, dz));
    g.translate(0, y, z);
    return g;
  };
  const w = k - GAP, side = w / 2 - FRAME / 2;
  return mergeGeometries([bar(w, FRAME, 0, H / 2 - FRAME / 2), bar(w, FRAME, 0, FRAME / 2 - H / 2),
                          bar(FRAME, H - 2 * FRAME, side, 0), bar(FRAME, H - 2 * FRAME, -side, 0)]);
}

const ROT = { '+x': 0, '-x': Math.PI, '+y': -Math.PI / 2, '-y': Math.PI / 2 };

// ---------- wheels: {x, y, z, dir, tyre}, see brickwish/wheels.py. One stud is 8 mm. ----------
const PIN_Y = 0.7;            // the axis above the bottom of the brick with the pin
export const TYRE_COLOR = '#23262a', RIM_COLOR = '#c9ced2';
const RIM = '18x14';          // the wheel that all three tyres fit on
const radius = wheel => parseFloat(wheel.tyre) / 16;
// how high the lowest layer is above the ground when the model stands on its wheels
export const rideHeight = wheels => (wheels.length ? radius(wheels[0]) - PIN_Y : 0);

const wheelCache = new Map();
// Returns { tyre, rim, edges }: geometries around the origin, with the axis of the wheel along X or Z.
export function wheelGeometry(wheel) {
  const key = wheel.tyre + wheel.dir;
  if (wheelCache.has(key)) return wheelCache.get(key);
  const r = radius(wheel), rim = 1.12;
  // profiles (distance from the axis, position along it) from the outer end to the inner one; a lathe wants them the other way
  const lathe = points => new THREE.LatheGeometry(points.map(([a, b]) => new THREE.Vector2(a, b)).reverse(), 40);
  // the tread has two grooves; the shoulders are round
  const half = [[rim - 0.1, 0.72], [rim + 0.08, 0.84], [r - 0.2, 0.85], [r - 0.05, 0.74], [r, 0.58], [r, 0.3], [r - 0.07, 0.27], [r - 0.07, 0.13], [r, 0.1]];
  const parts = {
    tyre: lathe([...half, ...half.map(([a, b]) => [a, -b]).reverse(), [rim - 0.1, 0.72]]),
    rim: lathe([[0, 0.62], [0.3, 0.62], [0.34, 0.95], [0.46, 0.95], [0.5, 0.5], [0.92, 0.62], [1.0, 0.98], [rim, 0.98], [rim, -0.98], [1.0, -0.98], [0.5, -0.3], [0, -0.3]]),
  };
  parts.edges = new THREE.EdgesGeometry(parts.tyre, 40);
  for (const g of Object.values(parts)) {
    if (wheel.dir[1] === 'x') g.rotateZ(wheel.dir[0] === '+' ? -Math.PI / 2 : Math.PI / 2);
    else g.rotateX(wheel.dir[0] === '+' ? Math.PI / 2 : -Math.PI / 2);
  }
  wheelCache.set(key, parts);
  return parts;
}

// Middle of the wheel in brick coordinates: [x, height, y] in studs
export function wheelCenter(wheel) {
  const s = wheel.dir[0] === '+' ? 1 : -1, alongX = wheel.dir[1] === 'x';
  return [wheel.x + (alongX ? s : 0), wheel.z * PLATE_H + PIN_Y, wheel.y + (alongX ? 0 : s)];
}

export const wheelLabel = tyre => text('wheel', { rim: RIM, tyre });

export function wheelIcon(tyre, height = null) {
  const r = parseFloat(tyre) / 2, s = 2 * r + 2;
  const size = height ? `style="height:${height}"` : `width="${s * 0.9}"`;
  const circle = (a, fill) => `<circle cx="${s / 2}" cy="${s / 2}" r="${a}" fill="${fill}" stroke="#1b2a3a" stroke-width="1.2"/>`;
  return `<svg viewBox="0 0 ${s} ${s}" ${size} aria-hidden="true">${circle(r, TYRE_COLOR)}${circle(9, RIM_COLOR)}${circle(2.6, '#8c9cab')}</svg>`;
}

const cache = new Map();
// Returns { mesh: geometry with studs, edges: outline geometry, glass: the pane of a window or undefined } of a part with the
// footprint h x w, `t` plates high, around its middle.
export function brickGeometry(h, w, t, shape = null) {
  const key = `${h}x${w}x${t}|${shape || ''}`;
  if (cache.has(key)) return cache.get(key);
  const kind = shapeKind(shape), dir = kind && kind !== 'round' ? shape.slice(-2) : '+x';
  const [d, k] = dir[1] === 'x' ? [h, w] : [w, h];   // along the direction of the shape, and across it
  const H = t * PLATE_H - GAP, top = t * PLATE_H / 2;
  let body, glass;
  if (kind === 'round') body = ni(new THREE.CylinderGeometry(0.47, 0.47, H, 28));
  else if (kind === 'corner') body = cornerBody(H);
  else if (kind === 'window') {
    body = windowFrame(k, H);
    glass = new THREE.BoxGeometry(0.12, H - 2 * FRAME, k - GAP - 2 * FRAME);
  } else if (kind === 'pin') {
    const pin = ni(new THREE.CylinderGeometry(0.3, 0.3, 1.5, 18));
    pin.rotateZ(Math.PI / 2);
    pin.translate(1.75, PIN_Y - top, 0);
    body = mergeGeometries([ni(new RoundedBoxGeometry(2 - GAP, H, 2 - GAP, 2, 0.05)), pin]);
  } else if (kind) body = slopeBody(kind, d, k, H);
  else body = ni(new RoundedBoxGeometry(d - GAP, H, k - GAP, 2, 0.05));
  const edges = new THREE.EdgesGeometry(kind ? body : new THREE.BoxGeometry(d - GAP, H, k - GAP), 25);
  const mesh = mergeGeometries([body, ...studCells(kind, d, k).map(([x, z]) => stud(x, z, top))]);
  for (const g of [mesh, edges, glass]) g?.rotateY(ROT[dir]);
  const out = { mesh, edges, glass };
  cache.set(key, out);
  return out;
}

const material = (color, glass) => new THREE.MeshStandardMaterial({ color: solid(color), roughness: glass ? 0.12 : 0.42, transparent: glass,
  opacity: glass ? parseInt(color.slice(7), 16) / 255 : 1, depthWrite: !glass });
// A mesh for the brick, in place (x, up, y from the corner of the grid); the pane of a window is its child.
export function brickMesh(brick, shape, color = brick[5] || '#f2b705') {
  const [h, w, x, y, z, , t] = brick, geometry = brickGeometry(h, w, t, shape);
  const mesh = new THREE.Mesh(geometry.mesh, material(color, isGlass(color)));
  mesh.position.set(x + h / 2, (z + t / 2) * PLATE_H, y + w / 2);
  mesh.castShadow = !isGlass(color);
  mesh.receiveShadow = true;
  if (geometry.glass) {
    const pane = new THREE.Mesh(geometry.glass, material(GLASS, true));
    mesh.add(pane);
  }
  return mesh;
}

// What identifies a part in the lists: its size along and across its direction, height and kind
export function partKey(brick, shape) {
  const [h, w, , , , , t] = brick, kind = shapeKind(shape);
  const turned = kind && kind !== 'round' ? shape.endsWith('y') : h > w;
  return `${turned ? `${w}x${h}` : `${h}x${w}`}x${t}|${kind}`;
}

export function partLabel(key) {
  const [dims, kind] = key.split('|'), [d, k, t] = dims.split('x').map(Number);
  const size = kind === 'window' ? `1x${k}x${t / 3}` : `${d}x${k}${t > 3 ? `x${t / 3}` : ''}`;
  return text(kind || (t === 1 ? 'plate' : 'brick'), { size });
}

// The part seen from above and the side, as it lies on the table; slopes show the side that goes down
export function partIcon(key, fill = '#f2b705', height = null) {
  const [dims, kind] = key.split('|'), [d, k, t] = dims.split('x').map(Number), H = t * PLATE_H;
  const ink = '#1b2a3a', base = new THREE.Color(solid(fill));
  const tone = (other, amount) => '#' + base.clone().lerp(new THREE.Color(other), amount).getHexString();
  // right: +X, towards the viewer on the left: +Z
  const to2d = ([x, y, z]) => [(x - z) * 0.87, (x + z) * 0.5 - y];
  const seen = [];
  const face = (corners, color, extra = '') => {
    const points = corners.map(to2d);
    seen.push(...points);
    return `<polygon points="${points.map(p => p.map(v => v.toFixed(2)).join()).join(' ')}" fill="${color}"${extra}/>`;
  };
  let body = '';
  if (kind === 'round') {
    const r = 0.47, [, y0] = to2d([0, H / 2, 0]);
    seen.push([-r - 0.1, y0 - 0.35], [r + 0.1, y0 + H + 0.35]);
    body = `<path d="M${-r} ${y0} v${H} a${r} ${r * 0.57} 0 0 0 ${2 * r} 0 v${-H}z" fill="${tone(ink, 0.2)}"/><ellipse cy="${y0}" rx="${r}" ry="${r * 0.57}" fill="${tone('#ffffff', 0.12)}"/>`;
  } else if (kind === 'corner') {
    const [top, right, left, rightWall, leftWall] = cornerFaces(H);
    body = face(top, tone('#ffffff', 0.12)) + face(right, tone(ink, 0.1)) + face(left, tone(ink, 0.2)) + face(rightWall, tone(ink, 0.16)) + face(leftWall, tone(ink, 0.3));
  } else {
    const side = profile(kind || 'box', d, H), z = k / 2;
    side.forEach(([x1, y1], i) => {
      const [x2, y2] = side[(i + 1) % side.length], nx = y2 - y1, ny = x1 - x2;   // outward
      if (nx + 1e-9 >= 0 && ny >= 0 && nx + ny > 1e-6)
        body += face([[x1, y1, z], [x1, y1, -z], [x2, y2, -z], [x2, y2, z]], nx < 1e-6 ? tone('#ffffff', 0.12) : tone(ink, ny < 1e-6 ? 0.16 : 0.06));
    });
    body += face(side.map(([x, y]) => [x, y, z]), tone(ink, 0.28));
    if (kind === 'window') {
      const a = H / 2 - 0.2, b = z - 0.2;
      body += face([[0.5, a, b], [0.5, a, -b], [0.5, -a, -b], [0.5, -a, b]], solid(GLASS));
    }
    if (kind === 'pin') {
      const [x, y] = to2d([1, PIN_Y - H / 2, 0]), [x2, y2] = to2d([2, PIN_Y - H / 2, 0]);
      seen.push([x2 + 0.3, y2 + 0.3]);
      body += `<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${ink}" stroke-width="0.56" stroke-linecap="round"/><line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${tone(ink, 0.16)}" stroke-width="0.42" stroke-linecap="round"/>`;
    }
  }
  const knobs = studCells(kind, d, k).map(([x, z]) => {
    const [cx, cy] = to2d([x, H / 2, z]);
    seen.push([cx, cy - 0.4]);
    return `<path d="M${cx - 0.3} ${cy - 0.17} v0.17 a0.3 0.17 0 0 0 0.6 0 v-0.17z" fill="${tone(ink, 0.16)}"/><ellipse cx="${cx}" cy="${cy - 0.17}" rx="0.3" ry="0.17" fill="${tone('#ffffff', 0.25)}"/>`;
  }).join('');
  const xs = seen.map(p => p[0]), ys = seen.map(p => p[1]), m = 0.08;
  const x0 = Math.min(...xs) - m, y0 = Math.min(...ys) - m, W = Math.max(...xs) + m - x0, V = Math.max(...ys) + m - y0;
  const size = height ? `style="height:${height}"` : `width="${(14 * W ** 0.72).toFixed(0)}"`;   // long parts a little smaller
  return `<svg viewBox="${[x0, y0, W, V].map(v => v.toFixed(2)).join(' ')}" ${size} aria-hidden="true"><g stroke="${ink}" stroke-width="0.06" stroke-linejoin="round"${isGlass(fill) ? ' fill-opacity="0.65"' : ''}>${body}${knobs}</g></svg>`;
}
