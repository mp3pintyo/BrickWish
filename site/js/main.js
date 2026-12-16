import { STRINGS, LANGUAGES } from './strings.js';
import { TABLES, DEFAULT_TABLE } from './theme.js';
import { partsOf, keyBricks } from './layout.js';

const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const query = new URLSearchParams(location.search);
const root = document.documentElement;

// ---------------------------------------------------------------------- language
let lang = query.get('lang') || localStorage.getItem('brickwish-lang') || (navigator.language || 'en').slice(0, 2);
if (!STRINGS[lang]) lang = 'en';
const t = (key, values = {}) => STRINGS[lang][key].replace(/\{(\w+)\}/g, (_, k) => values[k] ?? '');
const num = (x, digits = 0) => x.toLocaleString(lang, { maximumFractionDigits: digits });

let index, current, data, stage, parts = [];
const cache = new Map();

function values() {
  if (!current) return {};
  const esc = s => s.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);
  const took = Object.values(current.seconds).reduce((a, b) => a + b, 0);
  return { bricks: num(current.bricks), andWheels: current.wheels ? t('andWheels', { n: current.wheels }) : '', wheelNote: current.wheels ? t('wheelNote', { tyre: tyreSize(stage.model.wheels[0].tyre) }) : '',
           steps: num(current.steps), request: esc(current.request), english: esc(current.english),
           took: num(took), lang: LANGUAGES[lang][current.lang], load: num(current.load, 1), kinds: parts.length };
}

function translate() {
  root.lang = lang;
  document.title = t('title');
  const v = values();
  if (current) for (const el of $$('[data-t]')) el.innerHTML = t(el.dataset.t, v);
  else for (const el of $$('[data-t]')) if (!STRINGS[lang][el.dataset.t].includes('{')) el.innerHTML = t(el.dataset.t);
  for (const el of $$('[data-alt]')) el.alt = t(el.dataset.alt);
  for (const el of $$('[data-picture]')) el.src = el.parentElement.href = `img/${el.dataset.picture}${lang === 'en' ? '' : '-' + lang}.webp`;
  for (const a of $$('[data-lang]')) a.setAttribute('aria-current', String(a.dataset.lang === lang));
  if (current) { showParts(); lastStep = null; showTimes(); $('#scene').setAttribute('aria-label', t('sceneLabel', v)); showTest(); invalidate(); }
}
for (const a of $$('[data-lang]')) a.addEventListener('click', e => {
  e.preventDefault();
  lang = a.dataset.lang;
  localStorage.setItem('brickwish-lang', lang);
  translate(); measure();
});

// ---------------------------------------------------------------------- parts, drawn from above as in a building guide
const tyreSize = tyre => tyre.split('x').map(x => num(+x, 1)).join('×');
function partIcon(p) {
  if (p.tyre) {
    const s = p.long * 10 + 2, ring = (r, fill) => `<circle cx="${s / 2}" cy="${s / 2}" r="${r}" fill="${fill}" stroke="#12222f" stroke-width="1.3"/>`;
    return `<svg viewBox="0 0 ${s} ${s}" width="${s * 0.9}" aria-hidden="true">${ring(p.long * 5, '#23262a')}${ring(11.2, '#c9ced2')}${ring(3, '#8c9cab')}</svg>`;
  }
  const u = 10, pin = p.pin ? 14 : 0, W = p.long * u + 2, H = p.short * u + 2, hex = index.palette[p.color][0];
  let studs = '';
  for (let i = 0; i < p.long; i++) for (let j = 0; j < p.short; j++) studs += `<circle cx="${1 + u * (i + 0.5)}" cy="${1 + u * (j + 0.5)}" r="3"/>`;
  const dark = parseInt(hex.slice(1, 3), 16) * 0.3 + parseInt(hex.slice(3, 5), 16) * 0.59 + parseInt(hex.slice(5), 16) * 0.11 < 70;
  return `<svg viewBox="0 0 ${W + pin} ${H}" width="${(W + pin) * 0.9}" aria-hidden="true">${pin ? `<rect x="${W - 1}" y="${H / 2 - 3}" width="${pin}" height="6" rx="1.5" fill="${hex}" stroke="#12222f" stroke-width="1.3"/>` : ''}<rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="1.5" fill="${hex}" stroke="#12222f" stroke-width="1.3"/><g fill="#fff" fill-opacity="${dark ? 0.22 : 0.35}" stroke="#12222f" stroke-width=".9" stroke-opacity=".75">${studs}</g></svg>`;
}
const colorName = c => index.palette[c][lang === 'hu' ? 2 : 1];
const partName = p => p.tyre ? t('wheel', { tyre: tyreSize(p.tyre) }) : `<span class="sr">${colorName(p.color)}</span> ${p.short}×${p.long}${p.pin ? ' ' + t('pin') : ''}`;
const partHtml = p => `<li>${partIcon(p)}<span><b>${p.n}×</b> ${partName(p)}</span></li>`;

function showParts() {
  const room = innerWidth < 800 ? 6 : 14;
  const shown = parts.length > room ? parts.slice(0, room - 1) : parts;
  $('#parts').innerHTML = shown.map(partHtml).join('') + (shown.length < parts.length ? `<li class="more">${t('more', { n: parts.length - shown.length })}</li>` : '');
}

let lastStep = null;
function showStep(k) {
  if (k === lastStep) return;
  lastStep = k;
  $('#step-n').textContent = k;
  const now = stage.model.items.filter(b => b.step === k - 1), below = now.filter(b => b.fromBelow).length;
  $('#step-parts').innerHTML = partsOf(now).map(partHtml).join('');
  $('#step-parts').classList.toggle('empty', !now.length);
  $('#step-note').textContent = k === 0 ? t('stepStart') : stage.model.hold.has(k - 1) ? t('stepHold') : below ? t('stepBelow', { n: below }) : k === current.steps ? t(current.wheels ? 'stepWheels' : 'stepDone') : '';
}

function showTimes() {
  const names = { caption: 'tCaption', picture: 'tPicture', model: 'tModel', bricks: 'tBricks' };
  $('#times').innerHTML = Object.entries(names).map(([k, name]) =>
    `<li style="flex-grow:${current.seconds[k]}"><b>${num(current.seconds[k])} s</b><span>${t(name)}</span></li>`).join('');
}

// ---------------------------------------------------------------------- scrolling -> state
const stops = $$('.stop');
let marks = [], view = { w: 0, h: 0 }, smoothed = null, wide = true;

function measure() {
  const box = $('.stage').getBoundingClientRect();
  view = { w: Math.round(box.width), h: Math.round(box.height) };
  marks = stops.map(s => { const top = s.getBoundingClientRect().top + scrollY; return [top, Math.max(top, top + s.offsetHeight - view.h)]; });
  wide = view.w >= 900 && view.w > view.h;
  if (stage) {
    const { w, h } = view;
    stage.resize(w, h, wide ? { x: w * 0.42, y: h * 0.09, w: w * 0.55, h: h * 0.84 } : { x: w * 0.04, y: 64, w: w * 0.92, h: h * 0.46 });
    invalidate();
  }
}

function scrollState(y) {
  if (query.has('u')) return { u: +query.get('u'), build: +(query.get('b') || 0) };
  const last = marks.length - 1;
  let u = last, build = 1;
  for (let i = 0; i <= last; i++) {
    const [from, to] = marks[i];
    if (y < from) { u = i - 1 + clamp((y - marks[i - 1]?.[1]) / (from - marks[i - 1]?.[1]) || 0); break; }
    if (y <= to || i === last) { u = i; break; }
  }
  const [a, b] = marks[4];
  build = clamp((y - a) / (b - a));
  return { u: Math.max(0, u), build };
}

// ---------------------------------------------------------------------- the loop: draws only when something changed
let wanted = false, lastTime = 0, intro = null, leaving = null, drag = null, yaw = 0, spinV = 0, loadOn = false, load = 0;
function invalidate() { if (!wanted && stage?.model) { wanted = true; requestAnimationFrame(frame); } }

function frame(now) {
  wanted = false;
  const dt = Math.min(0.04, (now - lastTime) / 1000 || 0.016);
  lastTime = now;
  let again = false;
  const goal = scrollState(scrollY);
  if (!smoothed || reduced || query.has('u')) smoothed = reduced && !query.has('u') ? { u: Math.round(goal.u), build: goal.build } : goal;
  else {
    const k = 1 - Math.exp(-dt * 11);
    for (const key of ['u', 'build']) {
      const d = goal[key] - smoothed[key];
      if (Math.abs(d) > 0.0004) { smoothed[key] += d * k; again = true; } else smoothed[key] = goal[key];
    }
  }
  const s = stage.state;
  Object.assign(s, smoothed);

  if (leaving !== null) { leaving += dt / 0.5; s.leave = Math.min(1, leaving); again = true; if (leaving >= 1) { leaving = null; arrive(); s.leave = 0; } }
  if (intro !== null) { intro += dt / 1.9; s.intro = Math.min(1, intro); again = true; if (intro >= 1) intro = null; }
  if (!drag) {                                   // turns on after a throw, then settles back
    if (Math.abs(spinV) > 0.01) { yaw += spinV * dt; spinV *= Math.exp(-dt * 4); again = true; }
    else if (s.u % 1 && Math.abs(yaw) > 0.001) { yaw *= Math.exp(-dt * 5); again = true; }
    if (Math.abs(yaw) > Math.PI) yaw -= Math.sign(yaw) * 2 * Math.PI;
  }
  s.yaw = yaw;
  const testing = s.u > 4.5, loadGoal = loadOn && testing && !stage.gone.size ? 1 : 0   // the forces were worked out for the whole model;
  if (Math.abs(load - loadGoal) > 0.004) { load += (loadGoal - load) * (reduced ? 1 : 1 - Math.exp(-dt * 8)); again = true; } else load = loadGoal;
  s.load = load;
  if (stage.fallen.size) {
    if (!testing) reset();
    else if (stage.simulate(reduced ? 0.04 : dt)) again = true;
  }

  stops.forEach((el, i) => {
    const off = Math.abs(s.u - i), o = 1 - clamp((off - (wide ? 0.2 : 0.06)) / (wide ? 0.45 : 0.22));
    const txt = el.firstElementChild;
    if (txt.style.opacity !== String(o)) { txt.style.opacity = o; txt.style.visibility = o ? '' : 'hidden'; }
  });
  $('.stage').classList.toggle('pulling', testing);
  if (s.u > 2.5) showStep(s.u < 3.98 ? 0 : s.u > 4.02 ? current.steps : stage.stepAt(s.build));
  stage.render();
  if (!root.classList.contains('live')) root.classList.add('live');
  if (again) invalidate();
}
addEventListener('scroll', invalidate, { passive: true });
addEventListener('resize', measure);

// ---------------------------------------------------------------------- models
async function load3d(id) {
  if (!cache.has(id)) cache.set(id, fetch(`models/${id}.json`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).catch(e => { cache.delete(id); throw e; }));
  return cache.get(id);
}

let wish = 0;
async function choose(id, first = false) {
  const mine = ++wish, status = $('#status');
  status.textContent = t('loading');
  try { data = await load3d(id); } catch (e) { console.warn(e); if (mine === wish) status.textContent = t('failed'); return; }
  if (mine !== wish) return;
  status.textContent = '';
  choose.next = id;
  if (first || reduced) arrive(); else if (leaving === null) { leaving = 0; intro = null; stage.state.intro = 1; invalidate(); }
}

function arrive() {
  const id = choose.next;
  current = index.models.find(m => m.id === id);
  reset();
  stage.setModel(data, index.palette);
  parts = partsOf(stage.model.items);
  keys = keyBricks(stage.model, stage.gone);
  yaw = spinV = 0;
  intro = reduced || query.has('u') ? null : 0;
  stage.state.intro = intro ?? 1;
  root.style.setProperty('--table', TABLES[id] || DEFAULT_TABLE);
  $('meta[name=theme-color]').content = TABLES[id] || DEFAULT_TABLE;
  const img = $('#picture');
  img.src = `models/${id}.webp`; img.width = current.size[0]; img.height = current.size[1]; img.alt = current.english;
  translate(); measure();
}

// ---------------------------------------------------------------------- turning and pulling
const scene = $('#scene');
scene.addEventListener('pointerdown', e => { drag = { x: e.clientX, x0: e.clientX, y0: e.clientY, t: performance.now() }; spinV = 0; if (e.pointerType === 'mouse') scene.setPointerCapture(e.pointerId); });
scene.addEventListener('pointermove', e => {
  if (drag) {
    const dx = e.clientX - drag.x, now = performance.now();
    yaw -= dx * 0.007;
    spinV = -dx * 0.007 / Math.max(0.008, (now - drag.t) / 1000) * 0.6;
    drag.x = e.clientX; drag.t = now;
    invalidate();
  } else if (stage && stage.state.u > 4.8 && e.pointerType === 'mouse') {
    const r = scene.getBoundingClientRect(), i = stage.pick(e.clientX - r.left, e.clientY - r.top);
    if (i !== stage.hover) { stage.hover = i; scene.style.cursor = i < 0 ? '' : 'pointer'; invalidate(); }
  }
});
const drop = e => {
  if (!drag) return;
  const click = Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 6 && e.type === 'pointerup';
  if (performance.now() - drag.t > 80 || reduced) spinV = 0;
  drag = null;
  if (click && stage.state.u > 4.8) { const r = scene.getBoundingClientRect(), i = stage.pick(e.clientX - r.left, e.clientY - r.top); if (i >= 0) pull([i]); }
  invalidate();
};
scene.addEventListener('pointerup', drop);
scene.addEventListener('pointercancel', drop);
scene.addEventListener('pointerleave', () => { if (stage?.hover >= 0) { stage.hover = -1; invalidate(); } });

let last = null, keys = [];
function pull(list) { last = { pulled: list.length, wheel: list[0] >= current.bricks, fell: stage.pull(list) }; stage.hover = -1; keys = keyBricks(stage.model, stage.gone); showTest(); invalidate(); }
function reset() { if (!stage) return; const fresh = !stage.gone.size; stage.rebuild(); last = null; if (current && !fresh) { keys = keyBricks(stage.model, stage.gone); showTest(); } }
function showTest() {
  const gone = stage.gone.size, out = [...stage.gone].filter(i => i < current.bricks).length;
  $('#verdict').textContent = !last ? t('testHint') : last.wheel ? t('wheelOff')
    : `${t(last.pulled === 1 ? 'pulledOne' : 'pulledMany', { n: num(last.pulled) })} ${last.fell ? t('fell', { n: num(last.fell) }) : t('fellNone')} ${t('standing', { up: num(current.bricks - out), bricks: num(current.bricks) })}`;
  $('#again').disabled = !gone;
  $('#show-load').disabled = gone > 0;
  $('#legend').hidden = !loadOn || gone > 0;
  $('#weakest').disabled = !keys.length;
  $('#weakest').textContent = keys.length > 1 ? t('weakest', { n: keys.length }) : t('weakestOne');
}
$('#weakest').addEventListener('click', () => pull(keys));
$('#again').addEventListener('click', () => { reset(); if (!reduced) intro = 0; stage.state.intro = intro ?? 1; invalidate(); });
$('#show-load').addEventListener('change', e => { loadOn = e.target.checked; showTest(); invalidate(); });

$$('[data-copy]').forEach(b => b.addEventListener('click', async () => {
  await navigator.clipboard.writeText($(b.dataset.copy).textContent.trim());
  b.textContent = t('copied');
  setTimeout(() => { b.textContent = t('copy'); }, 1600);
}));

// ---------------------------------------------------------------------- start
translate();
try {
  index = await (await fetch('models/index.json')).json();
  const first = index.models.some(m => m.id === query.get('model')) ? query.get('model') : index.models[0].id;
  $('#wishes').innerHTML = index.models.map(m => `<label><input type="radio" name="wish" value="${m.id}"${m.id === first ? ' checked' : ''}><span lang="${m.lang}">${m.request}</span></label>`).join('');
  $('#wishes').addEventListener('change', e => choose(e.target.value));
  const { Stage } = await import('./stage.js');
  stage = new Stage(scene, { reduced });
  if (query.has('debug')) window.stage = stage;
  measure();
  await choose(first, true);
  await document.fonts.ready;
  measure();
} catch (e) {
  console.warn(e);
  stage = null;
  root.classList.add('no-gl');
}
