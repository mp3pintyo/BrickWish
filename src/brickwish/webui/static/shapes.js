// Brick, slope and round-brick geometry shared by the viewer (app.js) and the building guide (guide.html).
// Shapes come from the server (brickwish/detailing.py): null = plain brick, 'round', 'slope±x|y', 'inv±x|y';
// the direction is where the slope goes down, in brick coordinates (x along h -> three X, y along w -> three Z).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/BufferGeometryUtils.js';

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
  return shape === 'round' ? 'round' : shape.startsWith('inv') ? 'inv' : 'slope';
}

const KIND_HU = { '': '', round: ' henger', slope: ' ferde', inv: ' fordított ferde' };
export function partLabel(h, w, kind) {
  return `${Math.min(h, w)}x${Math.max(h, w)}${KIND_HU[kind || '']}`;
}

// Top-view SVG icon of a part. Slopes: the sloped row is hatched and has no studs (regular slope);
// inverted slopes are drawn with a dashed outline on the cut-away row.
export function partIcon(h, w, fill = '#f2b705', kind = '', height = null) {
  const long = Math.max(h, w), short = Math.min(h, w);
  const u = 8, W = long * u + 2, H = short * u + 2;
  const stud = '#' + new THREE.Color(fill).lerp(new THREE.Color('#ffffff'), 0.22).getHexString();
  const shade = '#' + new THREE.Color(fill).lerp(new THREE.Color('#1b2a3a'), 0.28).getHexString();
  const size = height ? `style="height:${height}"` : `width="${W * 1.6}"`;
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
      const low = kind && (alongLong ? i === long - 1 : j === short - 1);
      if (!low || kind === 'inv') cells.push([i, j]);
    }
    if (kind) {
      const [x, y, cw, ch] = alongLong ? [1 + u * (long - 1), 1, u, H - 2] : [1, 1 + u * (short - 1), W - 2, u];
      body += kind === 'slope'
        ? `<rect x="${x}" y="${y}" width="${cw}" height="${ch}" fill="${shade}"/>`
        : `<rect x="${x + 0.8}" y="${y + 0.8}" width="${cw - 1.6}" height="${ch - 1.6}" fill="none" stroke="#1b2a3a" stroke-width="0.8" stroke-dasharray="1.6 1.2"/>`;
    }
    for (const [i, j] of cells) studs += `<circle cx="${1 + u * i + u / 2}" cy="${1 + u * j + u / 2}" r="2.4"/>`;
  }
  return `<svg viewBox="0 0 ${W} ${H}" ${size} aria-hidden="true">${body}
    <g fill="${stud}" stroke="#1b2a3a" stroke-width="0.8">${studs}</g></svg>`;
}
