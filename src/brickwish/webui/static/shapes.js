// Brick, slope and round-brick geometry shared by the viewer (app.js) and the building guide (guide.html).
// Shapes come from the server (brickwish/detailing.py): null = plain brick, 'round', 'slope±x|y', 'inv±x|y' and
// 'pin±x|y', the 2x2 brick that carries a wheel (brickwish/wheels.py);
// the direction is where the slope goes down, in brick coordinates (x along h -> three X, y along w -> three Z).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/BufferGeometryUtils.js';
import { t as text } from './i18n.js';

export const BRICK_H = 1.2;   // brick height in stud pitches (9.6 mm / 8 mm)
const GAP = 0.04;
const LIP = 0.2;              // vertical edge left at the low end of a 45° slope (4 LDU)

const ni = g => (g.index ? g.toNonIndexed() : g);   // mergeGeometries needs all-indexed or all-non-indexed

function stud(x, z, top) {
  const s = ni(new THREE.CylinderGeometry(0.3, 0.3, 0.17, 18));
  s.translate(x, top + 0.085, z);
  return s;
}

// Slope body in canonical orientation: 2 long along X, going down towards +X, `k` wide along Z, centred.
function slopeBody(k, inverted) {
  const g = GAP / 2, H = BRICK_H - GAP, b = -H / 2, t = H / 2;
  const pts = inverted
    ? [[-1 + g, b], [0, b], [1 - g, t - LIP], [1 - g, t], [-1 + g, t]]
    : [[-1 + g, b], [1 - g, b], [1 - g, b + LIP], [0, t], [-1 + g, t]];
  const shape = new THREE.Shape(pts.map(([x, y]) => new THREE.Vector2(x, y)));
  const geo = new THREE.ExtrudeGeometry(shape, { depth: k - GAP, bevelEnabled: false });
  geo.translate(0, 0, -(k - GAP) / 2);
  return ni(geo);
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
  return [wheel.x + (alongX ? s : 0), wheel.z * BRICK_H + PIN_Y, wheel.y + (alongX ? 0 : s)];
}

export const wheelLabel = tyre => text('wheel', { rim: RIM, tyre });

export function wheelIcon(tyre, height = null) {
  const r = parseFloat(tyre) / 2, s = 2 * r + 2;
  const size = height ? `style="height:${height}"` : `width="${s * 0.9}"`;
  const circle = (a, fill) => `<circle cx="${s / 2}" cy="${s / 2}" r="${a}" fill="${fill}" stroke="#1b2a3a" stroke-width="1.2"/>`;
  return `<svg viewBox="0 0 ${s} ${s}" ${size} aria-hidden="true">${circle(r, TYRE_COLOR)}${circle(9, RIM_COLOR)}${circle(2.6, '#8c9cab')}</svg>`;
}

const cache = new Map();
// Returns { mesh: geometry with studs, edges: outline geometry } for a brick of footprint h x w drawn as `shape`.
export function brickGeometry(h, w, shape = null) {
  const key = `${h}x${w}|${shape || ''}`;
  if (cache.has(key)) return cache.get(key);
  const top = BRICK_H / 2;
  let body, studs = [];
  if (shape === 'round') {
    body = ni(new THREE.CylinderGeometry(0.47, 0.47, BRICK_H - GAP, 28));
    studs.push(stud(0, 0, top));
  } else if (shape && (shape.startsWith('slope') || shape.startsWith('inv'))) {
    const inverted = shape.startsWith('inv');
    const dir = shape.slice(-2);
    const k = dir[1] === 'x' ? w : h;
    body = slopeBody(k, inverted);
    for (let j = 0; j < k; j++) {
      const z = j + 0.5 - k / 2;
      studs.push(stud(-0.5, z, top));            // full row
      if (inverted) studs.push(stud(0.5, z, top));
    }
    const rot = new THREE.Matrix4().makeRotationY(ROT[dir]);
    body.applyMatrix4(rot);
    studs.forEach(s => s.applyMatrix4(rot));
  } else if (shape && shape.startsWith('pin')) {
    const pin = ni(new THREE.CylinderGeometry(0.3, 0.3, 1.5, 18));
    pin.rotateZ(Math.PI / 2);
    pin.translate(1.75, PIN_Y - BRICK_H / 2, 0);
    body = mergeGeometries([ni(new RoundedBoxGeometry(2 - GAP, BRICK_H - GAP, 2 - GAP, 2, 0.05)), pin]);
    body.rotateY(ROT[shape.slice(-2)]);
    for (const x of [-0.5, 0.5]) for (const z of [-0.5, 0.5]) studs.push(stud(x, z, top));
  } else {
    body = ni(new RoundedBoxGeometry(h - GAP, BRICK_H - GAP, w - GAP, 2, 0.05));
    for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) studs.push(stud(i + 0.5 - h / 2, j + 0.5 - w / 2, top));
  }
  const edges = shape ? new THREE.EdgesGeometry(body, 25)
                      : new THREE.EdgesGeometry(new THREE.BoxGeometry(h - GAP, BRICK_H - GAP, w - GAP));
  const out = { mesh: mergeGeometries([body, ...studs]), edges };
  cache.set(key, out);
  return out;
}

export function shapeKind(shape) {
  if (!shape) return '';
  return shape === 'round' ? 'round' : shape.slice(0, -2);
}

export function partLabel(h, w, kind) {
  return `${Math.min(h, w)}x${Math.max(h, w)}${kind ? text(kind) : ''}`;
}

// Top-view SVG icon of a part. Slopes: the sloped row is hatched and has no studs (regular slope);
// inverted slopes are drawn with a dashed outline on the cut-away row.
export function partIcon(h, w, fill = '#f2b705', kind = '', height = null) {
  const long = Math.max(h, w), short = Math.min(h, w);
  const u = 8, W = long * u + 2, H = short * u + 2, pin = kind === 'pin' ? 9 : 0;
  const stud = '#' + new THREE.Color(fill).lerp(new THREE.Color('#ffffff'), 0.22).getHexString();
  const shade = '#' + new THREE.Color(fill).lerp(new THREE.Color('#1b2a3a'), 0.28).getHexString();
  const size = height ? `style="height:${height}"` : `width="${(W + pin) * 1.6}"`;
  let body, studs = '';
  if (kind === 'round') {
    body = `<circle cx="${W / 2}" cy="${H / 2}" r="${u / 2 - 0.3}" fill="${fill}" stroke="#1b2a3a" stroke-width="1.2"/>`;
    studs = `<circle cx="${W / 2}" cy="${H / 2}" r="2.4"/>`;
  } else {
    body = `<rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="1.5" fill="${fill}" stroke="#1b2a3a" stroke-width="1.2"/>`;
    // the slope runs along the 2-long side: for 1x2 that is the long axis, for 2x2 / 2x4 the short axis
    const alongLong = short === 1 || long === 2;
    const cells = [];
    for (let i = 0; i < long; i++) for (let j = 0; j < short; j++) {
      const low = kind && !pin && (alongLong ? i === long - 1 : j === short - 1);
      if (!low || kind === 'inv') cells.push([i, j]);
    }
    if (pin) body += `<rect x="${W - 1}" y="${H / 2 - 2.4}" width="${pin}" height="4.8" rx="1" fill="${shade}" stroke="#1b2a3a" stroke-width="1.2"/>`;
    else if (kind) {
      const [x, y, cw, ch] = alongLong ? [1 + u * (long - 1), 1, u, H - 2] : [1, 1 + u * (short - 1), W - 2, u];
      body += kind === 'slope'
        ? `<rect x="${x}" y="${y}" width="${cw}" height="${ch}" fill="${shade}"/>`
        : `<rect x="${x + 0.8}" y="${y + 0.8}" width="${cw - 1.6}" height="${ch - 1.6}" fill="none" stroke="#1b2a3a" stroke-width="0.8" stroke-dasharray="1.6 1.2"/>`;
    }
    for (const [i, j] of cells) studs += `<circle cx="${1 + u * i + u / 2}" cy="${1 + u * j + u / 2}" r="2.4"/>`;
  }
  return `<svg viewBox="0 0 ${W + pin} ${H}" ${size} aria-hidden="true">${body}
    <g fill="${stud}" stroke="#1b2a3a" stroke-width="0.8">${studs}</g></svg>`;
}
