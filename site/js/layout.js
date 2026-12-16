// Pure geometry: where a brick stands in the model and where it lies on the table. No three.js here.
export const BRICK_H = 1.2;   // brick height in stud pitches (9.6 mm / 8 mm)
export const PIN_Y = 0.7;     // axis of a wheel above the bottom of the brick with the pin
const STEP = { '+x': [1, 0], '-x': [-1, 0], '+y': [0, 1], '-y': [0, -1] };

/** Model data from the JSON file -> bricks with positions. Model space: x right, y up, z towards the viewer. */
export function readModel(data) {
  const raw = data.bricks;
  const lo = [99, 99], hi = [-99, -99];
  let layers = 0;
  for (const [h, w, x, y, z] of raw) {
    lo[0] = Math.min(lo[0], x); hi[0] = Math.max(hi[0], x + h);
    lo[1] = Math.min(lo[1], y); hi[1] = Math.max(hi[1], y + w);
    layers = Math.max(layers, z + 1);
  }
  for (const [x, y, , dir] of data.wheels || []) {   // a wheel is 2 studs deep
    const [dx, dy] = STEP[dir];
    lo[0] = Math.min(lo[0], x + 2 * dx); hi[0] = Math.max(hi[0], x + 2 * dx);
    lo[1] = Math.min(lo[1], y + 2 * dy); hi[1] = Math.max(hi[1], y + 2 * dy);
  }
  const cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2;
  const below = new Set(data.below);
  const bricks = raw.map(([h, w, x, y, z, color, load, step], i) => ({
    i, h, w, x, y, z, color, load, step,
    long: Math.max(h, w), short: Math.min(h, w), turned: w > h,
    fromBelow: below.has(i), half: BRICK_H / 2,
    home: [x + h / 2 - cx, z * BRICK_H + BRICK_H / 2, cy - (y + w / 2)],
  }));
  // real wheels (brickwish/wheels.py), numbered after the bricks; each sits on the pin of a 2x2 brick and is pushed on last
  const steps = raw[raw.length - 1][7] + 1, wheels = (data.wheels || []).map(([x, y, z, dir, tyre], k) => {
    const [dx, dy] = STEP[dir], r = parseFloat(tyre) / 16, i = bricks.length + k;
    const carrier = bricks.find(b => b.x === x - 1 - dx && b.y === y - 1 - dy && b.z === z);
    carrier.pin = dir; carrier.wheel = i;
    return { i, k, tyre, r, long: 2 * r, short: 2 * r, half: 0.98, step: steps, out: [dx, 0, -dy], carrier: carrier.i,
             home: [x + dx - cx, z * BRICK_H + PIN_Y, cy - (y + dy)] };
  });
  for (const b of bricks) b.ground = b.z === 0 && (!wheels.length || !!b.pin);   // what the model stands on
  const ride = wheels.length ? wheels[0].r - PIN_Y : 0;       // how high the lowest layer is above the table
  return { bricks, wheels, items: [...bricks, ...wheels], ride, cx, cy, layers, steps: steps + (wheels.length ? 1 : 0), hold: new Set(data.hold),
           size: [hi[0] - lo[0], layers * BRICK_H + ride, hi[1] - lo[1]], links: links(bricks) };
}

/** Bricks that share at least one stud with each brick (above or below it). */
function links(bricks) {
  const at = new Map();
  const each = (b, z, f) => { for (let i = b.x; i < b.x + b.h; i++) for (let j = b.y; j < b.y + b.w; j++) f(`${i},${j},${z}`); };
  for (const b of bricks) each(b, b.z, k => at.set(k, b.i));
  return bricks.map(b => {
    const out = new Set();
    each(b, b.z + 1, k => at.has(k) && out.add(at.get(k)));
    each(b, b.z - 1, k => at.has(k) && out.add(at.get(k)));
    return [...out];
  });
}

/** Indices of the bricks that lose their connection to the ground when those in `gone` are missing. */
export function loose(model, gone) {
  const seen = new Set(), stack = [];
  for (const b of model.bricks) if (b.ground && !gone.has(b.i)) { seen.add(b.i); stack.push(b.i); }
  while (stack.length) for (const j of model.links[stack.pop()]) if (!seen.has(j) && !gone.has(j)) { seen.add(j); stack.push(j); }
  return model.bricks.filter(b => !seen.has(b.i) && !gone.has(b.i)).map(b => b.i);
}

/** The fewest bricks that cut the part from layer `top` upwards off the ground (smallest vertex cut, by maximum flow). */
function cutBelow(model, gone, top) {
  // every brick is two nodes, in (2i) and out (2i + 1), joined by a pipe of size 1
  const { bricks } = model, N = bricks.length, S = 2 * N, T = S + 1, to = [], cap = [], first = Array.from({ length: T + 1 }, () => []);
  const pipe = (a, b, c) => { first[a].push(to.length); to.push(b); cap.push(c); first[b].push(to.length); to.push(a); cap.push(0); };
  for (const b of bricks) {
    if (gone.has(b.i)) continue;
    pipe(2 * b.i, 2 * b.i + 1, b.z >= top ? 1e9 : 1);
    if (b.ground) pipe(S, 2 * b.i, 1e9);
    if (b.z >= top) pipe(2 * b.i + 1, T, 1e9);
    for (const j of model.links[b.i]) if (!gone.has(j)) pipe(2 * b.i + 1, 2 * j, 1e9);
  }
  for (;;) {
    const via = new Int32Array(T + 1).fill(-1), queue = [S];
    via[S] = -2;
    for (let q = 0; q < queue.length && via[T] === -1; q++) for (const e of first[queue[q]]) if (cap[e] > 0 && via[to[e]] === -1) { via[to[e]] = e; queue.push(to[e]); }
    if (via[T] === -1) return bricks.filter(b => !gone.has(b.i) && via[2 * b.i] !== -1 && via[2 * b.i + 1] === -1).map(b => b.i);
    for (let v = T; v !== S; v = to[via[v] ^ 1]) { cap[via[v]]--; cap[via[v] ^ 1]++; }
  }
}

/** The key bricks: the cut that brings down the most for the fewest bricks pulled. Returns their indices. */
export function keyBricks(model, gone) {
  let best = [], most = 0;
  for (let top = 1; top < model.layers; top++) {
    if (!model.bricks.some(b => b.z >= top && !gone.has(b.i))) break;
    const cut = cutBelow(model, gone, top);
    if (!cut.length) continue;
    const falls = loose(model, new Set([...gone, ...cut])).length, value = falls / (cut.length + 3);
    if (value > most) { most = value; best = cut; }
  }
  return best;
}

/** How a model on wheels comes to rest when some are gone: the plane y = a x + b z + c that its lowest points lie on, or
 *  null if it would fall over. Angles are small, so heights are enough. */
export function restingPlane(model, gone) {
  const points = model.wheels.filter(w => !gone.has(w.i)).map(w => [w.home[0], w.home[1] - w.r, w.home[2]]);
  const corners = [], mass = [0, 0, 0];
  for (const b of model.bricks) {
    if (gone.has(b.i)) continue;
    const size = b.h * b.w;
    mass[0] += size; mass[1] += size * b.home[0]; mass[2] += size * b.home[2];
    if (b.z === 0) for (const i of [-1, 1]) for (const j of [-1, 1]) corners.push([b.home[0] + i * b.h / 2, 0, b.home[2] + j * b.w / 2]);
  }
  if (corners.length) for (let k = 0; k < 16; k++) {           // the outermost ones are enough
    const u = Math.cos(k * Math.PI / 8 + 0.1), v = Math.sin(k * Math.PI / 8 + 0.1);
    points.push(corners.reduce((p, q) => (q[0] * u + q[2] * v > p[0] * u + p[2] * v ? q : p)));
  }
  const gx = mass[1] / mass[0], gz = mass[2] / mass[0];
  for (let i = 0; i < points.length; i++) for (let j = i + 1; j < points.length; j++) for (let k = j + 1; k < points.length; k++) {
    const [p, q, r] = [points[i], points[j], points[k]], det = (q[0] - p[0]) * (r[2] - p[2]) - (r[0] - p[0]) * (q[2] - p[2]);
    if (Math.abs(det) < 1e-6) continue;
    const s = ((gx - p[0]) * (r[2] - p[2]) - (r[0] - p[0]) * (gz - p[2])) / det, t = ((q[0] - p[0]) * (gz - p[2]) - (gx - p[0]) * (q[2] - p[2])) / det;
    if (s < 0 || t < 0 || s + t > 1) continue;                 // the centre of gravity is not above these three
    const dq = p[1] - q[1], dr = p[1] - r[1];
    const a = (dq * (r[2] - p[2]) - dr * (q[2] - p[2])) / det, b = ((q[0] - p[0]) * dr - (r[0] - p[0]) * dq) / det, c = -p[1] - a * p[0] - b * p[2];
    if (points.every(n => n[1] + a * n[0] + b * n[2] + c > -1e-6)) return { a, b, c };
  }
  return null;
}

/** Parts list: same size and colour together, the most common colour first, long parts first, wheels last. */
export function partsOf(bricks) {
  const groups = new Map(), perColor = new Map();
  for (const b of bricks) {
    const k = `${b.color}|${b.short}x${b.long}|${b.tyre || !!b.pin}`;
    if (!groups.has(k)) groups.set(k, { color: b.color, short: b.short, long: b.long, pin: !!b.pin, tyre: b.tyre, n: 0, bricks: [] });
    const g = groups.get(k);
    g.n++; g.bricks.push(b);
    perColor.set(b.color, (perColor.get(b.color) || 0) + 1);
  }
  return [...groups.values()].sort((a, b) => !!a.tyre - !!b.tyre || perColor.get(b.color) - perColor.get(a.color) || a.color - b.color
    || b.short * b.long - a.short * a.long || b.long - a.long);
}

/** Lays all bricks out in rows, sorted, `aspect` = width / depth wanted. Returns positions and the size of the field. */
export function layOut(bricks, aspect) {
  const parts = partsOf(bricks), GAP = 0.7;
  const pack = width => {
    const pos = [];
    let x = 0, z = 0, depth = 0, color = null, used = 0;
    for (const p of parts) {
      const span = p.long + (p.pin ? 1.5 : 0);
      for (const b of p.bricks) {
        if (x > 0 && (x + span > width || color !== p.color)) { x = 0; z += depth + GAP; depth = 0; }
        pos[b.i] = [x + p.long / 2, z + p.short / 2];
        x += span + GAP;
        depth = Math.max(depth, p.short);
        color = p.color;
        used = Math.max(used, x - GAP);
      }
    }
    return { pos, w: used, d: z + depth };
  };
  let best = null;
  for (let w = 14; w < 120; w += 2) {
    const r = pack(w), off = Math.abs(Math.log(r.w / r.d / aspect));
    if (!best || off < best.off) best = { ...r, off };
  }
  for (const p of best.pos) { p[0] -= best.w / 2; p[1] -= best.d / 2; }
  return best;
}
