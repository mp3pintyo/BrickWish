// Small drawings of the parts, seen from above and the side, as in a building guide. The same as in the program (static/shapes.js).
import { PLATE_H, PIN_Y, profile, cornerFaces, studCells } from './layout.js';

const INK = '#12222f', LIGHT = '#ffffff';
const parts = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
const blend = (a, b, amount) => '#' + parts(a).map((v, i) => Math.round(v + (parts(b)[i] - v) * amount).toString(16).padStart(2, '0')).join('');

export function wheelIcon(p) {
  const s = p.long * 10 + 2, ring = (r, fill) => `<circle cx="${s / 2}" cy="${s / 2}" r="${r}" fill="${fill}" stroke="${INK}" stroke-width="1.3"/>`;
  return `<svg viewBox="0 0 ${s} ${s}" width="${s * 0.9}" aria-hidden="true">${ring(p.long * 5, '#23262a')}${ring(11.2, '#c9ced2')}${ring(3, '#8c9cab')}</svg>`;
}

/** `hex`: its colour, with opacity if it is glass; `pane`: that of the glass in windows. */
export function partIcon({ kind, a, c, t }, hex, pane) {
  const H = t * PLATE_H, fill = hex.slice(0, 7), tone = (other, amount) => blend(fill, other, amount);
  const to2d = ([x, y, z]) => [(x - z) * 0.87, (x + z) * 0.5 - y];    // to the right +X, towards the viewer on the left +Z
  const seen = [];
  const face = (corners, color) => {
    const points = corners.map(to2d);
    seen.push(...points);
    return `<polygon points="${points.map(p => p.map(v => v.toFixed(2)).join()).join(' ')}" fill="${color}"/>`;
  };
  let body = '';
  if (kind === 'round') {
    const r = 0.47, y = -H / 2;
    seen.push([-r - 0.1, y - 0.35], [r + 0.1, y + H + 0.35]);
    body = `<path d="M${-r} ${y} v${H} a${r} ${r * 0.57} 0 0 0 ${2 * r} 0 v${-H}z" fill="${tone(INK, 0.2)}"/><ellipse cy="${y}" rx="${r}" ry="${r * 0.57}" fill="${tone(LIGHT, 0.12)}"/>`;
  } else if (kind === 'corner') {
    const colors = [tone(LIGHT, 0.12), tone(INK, 0.1), tone(INK, 0.2), tone(INK, 0.16), tone(INK, 0.3)];
    body = cornerFaces(H).slice(0, 5).map((f, i) => face(f, colors[i])).join('');
  } else {
    const side = profile(kind, a, H), z = c / 2;
    side.forEach(([x1, y1], i) => {
      const [x2, y2] = side[(i + 1) % side.length], nx = y2 - y1, ny = x1 - x2;   // outward
      if (nx > -1e-9 && ny >= 0 && nx + ny > 1e-6)
        body += face([[x1, y1, z], [x1, y1, -z], [x2, y2, -z], [x2, y2, z]], nx < 1e-6 ? tone(LIGHT, 0.12) : tone(INK, ny < 1e-6 ? 0.16 : 0.06));
    });
    body += face(side.map(([x, y]) => [x, y, z]), tone(INK, 0.28));
    if (kind === 'window') { const y = H / 2 - 0.2, w = z - 0.2; body += face([[0.5, y, w], [0.5, y, -w], [0.5, -y, -w], [0.5, -y, w]], pane.slice(0, 7)); }
    if (kind === 'pin') {
      const [x1, y1] = to2d([1, PIN_Y - H / 2, 0]), [x2, y2] = to2d([2, PIN_Y - H / 2, 0]);
      seen.push([x2 + 0.3, y2 + 0.3]);
      for (const [color, width] of [[INK, 0.56], [tone(INK, 0.16), 0.42]]) body += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}" stroke-linecap="round"/>`;
    }
  }
  const knobs = studCells(kind, a, c).map(([x, z]) => {
    const [cx, cy] = to2d([x, H / 2, z]).map(v => +v.toFixed(2));
    seen.push([cx, cy - 0.4]);
    return `<path d="M${cx - 0.3} ${cy - 0.17} v0.17 a0.3 0.17 0 0 0 0.6 0 v-0.17z" fill="${tone(INK, 0.16)}"/><ellipse cx="${cx}" cy="${cy - 0.17}" rx="0.3" ry="0.17" fill="${tone(LIGHT, 0.25)}"/>`;
  }).join('');
  const xs = seen.map(p => p[0]), ys = seen.map(p => p[1]), m = 0.08, x0 = Math.min(...xs) - m, y0 = Math.min(...ys) - m;
  const w = Math.max(...xs) + m - x0, h = Math.max(...ys) + m - y0;
  return `<svg viewBox="${[x0, y0, w, h].map(v => v.toFixed(2)).join(' ')}" width="${(14 * w ** 0.72).toFixed(0)}" aria-hidden="true"><g stroke="${INK}" stroke-width="0.06" stroke-linejoin="round"${hex.length > 7 ? ' fill-opacity="0.65"' : ''}>${body}${knobs}</g></svg>`;
}
