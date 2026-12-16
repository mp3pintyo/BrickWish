import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { RoundedBoxGeometry } from 'three/addons/RoundedBoxGeometry.js';
import { brickGeometry as partGeometry, partIcon, partLabel, rideHeight, shapeKind, wheelCenter, wheelGeometry, wheelIcon,
         wheelLabel, BRICK_H, RIM_COLOR, TYRE_COLOR } from './shapes.js';
import { lang, onLanguage, t } from './i18n.js';

const WORLD = 20;
const REDUCED_MOTION = matchMedia('(prefers-reduced-motion: reduce)').matches;

const LAYER_COLORS = ['#f2b705', '#2f7dba', '#e9eef2', '#3f8a4e', '#d8572a', '#7a8fa3', '#f5d76e', '#24486b'];
const COOL = new THREE.Color('#2f7dba'), WARM = new THREE.Color('#e89b1c'), BAD = new THREE.Color('#c8372d');

// ---------------- three.js scene ----------------
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color('#d9e2ea');
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 500);
camera.position.set(26, 24, 30);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.target.set(0, 4, 0);

scene.add(new THREE.HemisphereLight('#ffffff', '#8796a6', 1.6));
const sun = new THREE.DirectionalLight('#ffffff', 2.2);
sun.position.set(18, 34, 12);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -18, right: 18, top: 18, bottom: -18, near: 1, far: 90 });
scene.add(sun);

// Baseplate with studs
const plate = new THREE.Mesh(
  new RoundedBoxGeometry(WORLD + 0.4, 0.3, WORLD + 0.4, 2, 0.08),
  new THREE.MeshStandardMaterial({ color: '#b9c7d4', roughness: 0.85 }));
plate.position.y = -0.15;
plate.receiveShadow = true;
scene.add(plate);
{
  const studGeo = new THREE.CylinderGeometry(0.3, 0.3, 0.17, 20);
  const studs = new THREE.InstancedMesh(studGeo, plate.material, WORLD * WORLD);
  const m = new THREE.Matrix4();
  let i = 0;
  for (let x = 0; x < WORLD; x++) for (let y = 0; y < WORLD; y++) {
    m.makeTranslation(x + 0.5 - WORLD / 2, 0.085, y + 0.5 - WORLD / 2);
    studs.setMatrixAt(i++, m);
  }
  studs.receiveShadow = true;
  scene.add(studs);
}

const group = new THREE.Group();
group.scale.z = -1;       // brick y points away from the viewer; without this every model would be mirrored
scene.add(group);
let meshes = [];          // index = brick index
let bricks = [];          // [h, w, x, y, z(, colour hex)]
let scores = [];
let shapes = [];          // per brick: null | 'round' | 'slope±x|y' | 'inv±x|y' | 'pin±x|y' (brickwish/detailing.py)
let wheels = [];          // {x, y, z, dir, tyre} (brickwish/wheels.py); a model with wheels stands on them
let wheelMeshes = [];
// Slopes and round bricks where they fit; off: rectangular bricks only, as the model generated them
let detail = localStorage.getItem('brickwish-detail') !== 'off';
const isPin = shape => Boolean(shape && shape.startsWith('pin'));   // a part of its own, not a detail
const shapeOf = i => ((detail || isPin(shapes[i])) && shapes[i]) || null;
let colorMode = 'layers';
const anims = [];

const hasColors = () => bricks.some(b => b[5]);

function brickColor(i) {
  const [, , , , z, c] = bricks[i];
  if (colorMode === 'model') return new THREE.Color(c || '#f2b705');
  if (colorMode === 'mono') return new THREE.Color('#f2b705');
  if (colorMode === 'stability' && scores.length) {
    const s = scores[i];
    if (s >= 1) return BAD.clone();
    return COOL.clone().lerp(WARM, Math.min(1, s));
  }
  return new THREE.Color(LAYER_COLORS[z % LAYER_COLORS.length]);
}

function addBrick(b, animate = true) {
  const [h, w, x, y, z] = b;
  bricks.push(b);
  const mat = new THREE.MeshStandardMaterial({ roughness: 0.42, metalness: 0.0, transparent: true });
  const mesh = new THREE.Mesh(partGeometry(h, w, shapeOf(bricks.length - 1)).mesh, mat);
  const target = new THREE.Vector3(x + h / 2 - WORLD / 2, z * BRICK_H + BRICK_H / 2, y + w / 2 - WORLD / 2);
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.userData.target = target;
  mat.color = brickColor(bricks.length - 1);
  group.add(mesh);
  meshes.push(mesh);
  if (animate && !REDUCED_MOTION) {
    mesh.position.copy(target).add(new THREE.Vector3(0, 3, 0));
    mat.opacity = 0;
    anims.push({ mesh, t0: performance.now(), dur: 220 });
  } else {
    mesh.position.copy(target);
    mat.opacity = 1;
  }
}

function truncate(keep) {
  for (const m of meshes.slice(keep)) group.remove(m);
  meshes = meshes.slice(0, keep);
  bricks = bricks.slice(0, keep);
}

function clearModel() { truncate(0); scores = []; shapes = []; setWheels([]); }

const TYRE = new THREE.MeshStandardMaterial({ color: TYRE_COLOR, roughness: 0.85 });
const RIM = new THREE.MeshStandardMaterial({ color: RIM_COLOR, roughness: 0.4 });
function setWheels(list) {
  wheelMeshes.forEach(m => group.remove(m));
  wheels = list;
  wheelMeshes = list.flatMap(w => {
    const g = wheelGeometry(w), [x, up, y] = wheelCenter(w);
    return [[g.tyre, TYRE], [g.rim, RIM]].map(([geometry, material]) => {
      const m = new THREE.Mesh(geometry, material);
      m.position.set(x - WORLD / 2, up, y - WORLD / 2);
      m.castShadow = m.receiveShadow = true;
      group.add(m);
      return m;
    });
  });
  showWheels(true);
}

// With its wheels on, the model stands on them (on the studs of the plate); before, its lowest layer is on the plate
function showWheels(on) {
  wheelMeshes.forEach(m => { m.visible = on; });
  group.position.y = on && wheels.length ? rideHeight(wheels) + 0.17 : 0;
  group.updateMatrixWorld(true);
}

// rebuilds the meshes with the current shapes (detail toggle, shapes arriving later)
function rebuildMeshes() {
  const keep = bricks;
  truncate(0);
  keep.forEach(b => addBrick(b, false));
  recolor();
}

const detailBtn = document.getElementById('detail');
function syncDetailButton() {
  detailBtn.setAttribute('aria-pressed', String(detail));
  document.getElementById('detail-tools').hidden = !shapes.some(s => s && !isPin(s));
}
detailBtn.addEventListener('click', () => {
  detail = !detail;
  localStorage.setItem('brickwish-detail', detail ? 'on' : 'off');
  syncDetailButton();
  rebuildMeshes();
});

async function ensureShapes(model) {
  if (model.shapes) { shapes = model.shapes; return; }
  try {
    const r = await fetch('/api/detail', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                            body: JSON.stringify({ txt: model.txt, wheels: model.wheels || [] }) });
    if (r.ok) model.shapes = (await r.json()).shapes;
  } catch { /* older server: plain bricks */ }
  if (model === current) { shapes = model.shapes || []; syncDetailButton(); rebuildMeshes(); }
}

function setColorMode(mode) {
  colorMode = mode;
  document.querySelectorAll('[data-color]').forEach(o => o.setAttribute('aria-pressed', String(o.dataset.color === mode)));
}

// a model with brick colours is shown in its own colours; the colour button only exists for such models
function syncColorButton() {
  const btn = document.querySelector('[data-color=model]');
  btn.hidden = !hasColors();
  if (hasColors()) setColorMode('model');
  else if (colorMode === 'model') setColorMode('layers');
}

function recolor() {
  if (steps.length && !showAll) { setStep(+stepRange.value); }
  else meshes.forEach((m, i) => m.material.color = brickColor(i));
  document.getElementById('legend').hidden = colorMode !== 'stability' || !scores.length;
}

function frameModel() {
  if (!meshes.length) return;
  resize();
  const box = new THREE.Box3();
  meshes.forEach(m => { m.position.copy(m.userData.target); box.expandByObject(m); });
  wheelMeshes.forEach(m => { if (m.visible) box.expandByObject(m); });
  const c = box.getCenter(new THREE.Vector3());
  controls.target.copy(c);
  const dir = camera.position.clone().sub(controls.target).normalize();
  camera.position.copy(c).add(dir);
  camera.lookAt(c);
  camera.updateMatrixWorld();
  // the smallest distance at which all corners of the model are inside the picture
  const tanY = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.82, tanX = tanY * camera.aspect * (1 - panelWidth / canvas.clientWidth);
  let distance = 12;
  for (let k = 0; k < 8; k++) {
    const p = new THREE.Vector3(k & 1 ? box.max.x : box.min.x, k & 2 ? box.max.y : box.min.y, k & 4 ? box.max.z : box.min.z)
      .applyMatrix4(camera.matrixWorldInverse);
    distance = Math.max(distance, 1 + p.z + Math.max(Math.abs(p.x) / tanX, Math.abs(p.y) / tanY));
  }
  camera.position.copy(c).addScaledVector(dir, distance);
}

let panelWidth = 0;
function resize() {
  const { clientWidth: w, clientHeight: h } = canvas.parentElement;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  // the model stands in the middle of the part that the steps panel (bottom left) leaves free
  panelWidth = meshes.length && w > 900 ? 464 : 0;
  camera.setViewOffset(w, h, -panelWidth / 2, 0, w, h);
}
addEventListener('resize', resize);
resize();

renderer.setAnimationLoop(now => {
  for (let k = anims.length - 1; k >= 0; k--) {
    const a = anims[k];
    const t = Math.min(1, (now - a.t0) / a.dur);
    const e = 1 - Math.pow(1 - t, 3);
    a.mesh.position.y = a.mesh.userData.target.y + 3 * (1 - e);
    a.mesh.material.opacity = e;
    if (t >= 1) anims.splice(k, 1);
  }
  controls.update();
  renderer.render(scene, camera);
});

// ---------------- assembly instructions (steps planned by the server, see brickwish/instructions.py) -------------
const stepsBox = document.getElementById('steps');
const stepRange = document.getElementById('step-range');
const stepAll = document.getElementById('step-all');
let steps = [];           // [{bricks: [i...], z, from_below: [i...], stable}], at the end {bricks: [], wheels} for a vehicle
let stepOf = [];          // brick index -> step index
let showAll = true;
let guide = null;         // last /api/instructions answer

async function setupSteps() {
  steps = []; stepOf = []; guide = null;
  stepsBox.hidden = true;
  document.getElementById('guide-btn').hidden = true;   // until this model's guide is ready
  if (!bricks.length || !current) return;
  const model = current;
  const plan = async check => {
    const r = await fetch('/api/instructions', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ txt: model.txt, wheels, check, colors: hasColors() ? bricks.map(b => b[5] || null) : null }) });
    if (!r.ok) throw new Error(r.status);
    return r.json();
  };
  try {
    const d = await plan(false);
    if (model !== current) return;   // another model was loaded meanwhile
    guide = d;
    steps = d.steps;
  } catch {
    // server without the endpoint: fall back to one step per layer
    const layers = [...new Set(bricks.map(b => b[4]))].sort((a, b) => a - b);
    steps = layers.map(z => ({ bricks: bricks.map((b, i) => i).filter(i => bricks[i][4] === z), z, from_below: [],
                               stable: null }));
  }
  steps.forEach((st, k) => st.bricks.forEach(i => { stepOf[i] = k; }));
  stepsBox.hidden = false;
  stepRange.max = steps.length;
  document.getElementById('step-total').textContent = steps.length;
  document.getElementById('guide-btn').hidden = !guide;
  setStep(steps.length, true);
  if (!guide) return;
  // the physics check of every step takes up to half a minute: its "hold it" notes are added when it is ready
  const checked = await plan(true).catch(() => null);
  if (!checked || model !== current) return;
  checked.steps.forEach((s, k) => { steps[k].stable = s.stable; });
  if (!showAll) setStep(+stepRange.value);
}

function setStep(k, all = false) {
  if (!steps.length) return;
  k = Math.max(1, Math.min(steps.length, k));
  showAll = all;
  stepAll.setAttribute('aria-pressed', String(all));
  stepRange.value = k;
  document.getElementById('step-n').textContent = k;
  const st = steps[k - 1];
  const faded = new THREE.Color('#c3ced8');
  meshes.forEach((m, i) => {
    const s = stepOf[i] ?? 0;
    m.visible = all || s <= k - 1;
    // Earlier steps stay solid but fade towards the plate colour, so the new bricks stand out
    m.material.color = all || s === k - 1 ? brickColor(i) : brickColor(i).lerp(faded, 0.72);
    m.material.opacity = 1;
  });
  showWheels(all || Boolean(st.wheels));
  const notes = [];
  if (!all) {
    notes.push(st.wheels ? t('putWheels') : t('layer', { n: st.z + 1 }));
    if (st.from_below.length)
      notes.push(st.from_below.length === st.bricks.length ? t('belowAll')
                 : t('belowSome', { n: st.from_below.length }));
    if (st.stable === false) notes.push(t('hold'));
  }
  const noteEl = document.getElementById('step-note');
  noteEl.textContent = notes.join('; ');
  noteEl.classList.toggle('warn', !all && st.stable === false);
  renderParts(all ? null : st.bricks, all ? wheels : st.wheels || []);
}

// parts by footprint and shape, and by colour for colour models
function partCounts(indices) {
  const counts = new Map();
  for (const i of indices) {
    const [h, w, , , , c] = bricks[i];
    const key = `${Math.min(h, w)}x${Math.max(h, w)}|${shapeKind(shapeOf(i))}|${c || ''}`;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  return [...counts].sort((a, b) => b[1] - a[1]);
}

function renderParts(indices, withWheels) {
  const list = document.getElementById('parts');
  list.setAttribute('aria-label', t(indices ? 'partsStep' : 'partsAll'));
  list.innerHTML = partCounts(indices ?? bricks.map((b, i) => i)).map(([k, n]) => {
    const [dims, kind, c] = k.split('|');
    const [a, b] = dims.split('x').map(Number);
    const label = partLabel(a, b, kind);
    return `<li title="${label}">${partIcon(a, b, c || undefined, kind)}<span class="qty">${n}</span><span>${label}</span></li>`;
  }).join('') + (withWheels.length ? `<li title="${wheelLabel(withWheels[0].tyre)}">${wheelIcon(withWheels[0].tyre)}<span class="qty">${withWheels.length}</span>`
                                    + `<span>${wheelLabel(withWheels[0].tyre)}</span></li>` : '');
}

stepRange.addEventListener('input', () => setStep(+stepRange.value));
document.getElementById('step-prev').onclick = () => setStep((showAll ? steps.length : +stepRange.value) - 1);
document.getElementById('step-next').onclick = () => setStep(+stepRange.value + 1);
stepAll.onclick = () => setStep(+stepRange.value, !showAll);

// ---------------- UI ----------------
const form = document.getElementById('prompt-form');
const promptEl = document.getElementById('prompt');
const buildBtn = document.getElementById('build-btn');
const statusEl = document.getElementById('status');
const modelSel = document.getElementById('model');
let current = null;
let es = null;

const ex = document.getElementById('examples');
function renderExamples() {
  ex.replaceChildren(...t('examples').map(text => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    b.onclick = () => { promptEl.value = text; promptEl.focus(); };
    return b;
  }));
}
renderExamples();

document.getElementById('temperature').addEventListener('input', e =>
  document.getElementById('temp-out').textContent = (+e.target.value).toFixed(2));
const guidanceEl = document.getElementById('guidance'), guidanceAuto = document.getElementById('guidance-auto');
const showGuidance = () => document.getElementById('guidance-out').textContent =
  guidanceAuto.checked ? t('auto') : (+guidanceEl.value).toFixed(1);
guidanceEl.addEventListener('input', () => { guidanceAuto.checked = false; showGuidance(); });
guidanceAuto.addEventListener('change', showGuidance);

fetch('/api/models').then(r => r.json()).then(d => {
  modelSel.innerHTML = d.models.map(m => `<option value="${m.id}">${m.label}</option>`).join('');
  renderModes();
  modelSel.value = d.loaded || d.default;
  kinds = Object.fromEntries(d.models.map(m => [m.id, m.kind]));
  syncKind(kinds[modelSel.value]);
});
let kinds = {};
const MODES = { text3d: 'modeText3d', 'AvaLovelace/BrickGPT': 'modeOriginal' };   // the others are named after their folder
function renderModes() {
  for (const o of modelSel.options) if (MODES[o.value]) o.textContent = t(MODES[o.value]);
}
// settings and figures that only belong to one way of building
function syncKind(kind) {
  document.querySelectorAll('[data-for]').forEach(el => { el.hidden = el.dataset.for !== kind; });
}
modelSel.addEventListener('change', () => syncKind(kinds[modelSel.value]));
document.getElementById('size').addEventListener('input', e =>
  document.getElementById('size-out').textContent = e.target.value);

const progressEl = document.getElementById('progress'), pictureEl = document.getElementById('picture');
// nothing to tell when the wish was in English already
const translation = (english, prompt) => (english && english.toLowerCase() !== prompt.trim().toLowerCase() ? english : null);
let pictureEnglish = null;
function showPicture(src, english) {
  pictureEnglish = english;
  pictureEl.hidden = !src;
  if (src) pictureEl.querySelector('img').src = src;
  // the translation shows at once if the request was misunderstood
  pictureEl.querySelector('figcaption').textContent = t('pictureNote') + (english ? ' ' + t('pictureEnglish', { text: english }) : '');
}

let status = ['start', {}];   // kept, so that it can be said again in the other language
function setStatus(key, data = {}, error = false) {
  status = [key, data];
  statusEl.textContent = t(key, data);
  statusEl.classList.toggle('error', error);
}
setStatus('start');

const seconds = s => `${s.toLocaleString(lang, { minimumFractionDigits: 1, maximumFractionDigits: 1 })} s`;
let stats = null;
function showStats(d) {
  stats = d;
  document.getElementById('stats').hidden = false;
  document.getElementById('st-bricks').textContent = d.n ?? bricks.length;
  document.getElementById('st-time').textContent = d.time != null ? seconds(d.time) : '…';
  document.getElementById('st-regen').textContent = d.regen ?? 0;
  document.getElementById('st-stable').textContent = d.stable == null ? '…' : t(d.stable ? 'yes' : 'no');
}

function setBuilding(on) {
  buildBtn.disabled = on;
  buildBtn.textContent = t(on ? 'building' : 'build');
}
setBuilding(false);

const STAGES = { caption: 'stageCaption', picture: 'stagePicture', model: 'stageModel', bricks: 'stageBricks', load: 'stageLoad',
                 generate: 'stageGenerate' };
form.addEventListener('submit', e => {
  e.preventDefault();
  const prompt = promptEl.value.trim();
  if (!prompt) { setStatus('needPrompt', {}, true); promptEl.focus(); return; }
  if (es) es.close();
  clearModel();
  stepsBox.hidden = true;
  document.getElementById('exports').hidden = true;
  setBuilding(true);
  let regen = 0;
  const t0 = performance.now();
  showStats({ n: 0, regen: 0 });
  showPicture(null);
  const clock = setInterval(() => {
    document.getElementById('st-time').textContent = `${Math.round((performance.now() - t0) / 1000)} s`;
  }, 1000);
  const q = new URLSearchParams({
    prompt, model: modelSel.value, seed: document.getElementById('seed').value,
    temperature: document.getElementById('temperature').value,
    max_regenerations: document.getElementById('regens').value,
    candidates: document.getElementById('candidates').value,
    ...(guidanceAuto.checked ? {} : { guidance: guidanceEl.value }),
    translate: document.getElementById('translate').value,
    size: document.getElementById('size').value,
    wheels: document.getElementById('wheels').checked,
  });
  es = new EventSource('/api/generate?' + q);
  const finish = () => { clearInterval(clock); progressEl.hidden = true; es.close(); es = null; setBuilding(false); };
  es.addEventListener('status', ev => {
    const d = JSON.parse(ev.data);
    setStatus(STAGES[d.stage] || d.message, d);   // a message: from a server started before an update
    progressEl.hidden = d.progress == null;
    if (d.progress != null) progressEl.value = d.progress;
  });
  es.addEventListener('picture', ev => { const p = JSON.parse(ev.data); showPicture(p.src, translation(p.english, prompt)); });
  es.addEventListener('translated', ev => setStatus('inEnglish', JSON.parse(ev.data)));
  es.addEventListener('brick', ev => {
    const nb = JSON.parse(ev.data);
    const colorBtn = document.querySelector('[data-color=model]');
    if (nb[5] && colorBtn.hidden) { colorBtn.hidden = false; setColorMode('model'); recolor(); }
    addBrick(nb);
    if (bricks.length % 5 === 0) showStats({ n: bricks.length, regen, time: (performance.now() - t0) / 1000 });
  });
  es.addEventListener('candidate', ev => {
    const d = JSON.parse(ev.data);
    regen = 0;
    truncate(0);
    setStatus('variant', { k: d.k + 1, n: d.n });
    showStats({ n: 0, regen });
  });
  es.addEventListener('rollback', ev => {
    regen++;
    truncate(JSON.parse(ev.data).keep);
    setStatus('rollback', { n: regen });
    showStats({ n: bricks.length, regen });
  });
  es.addEventListener('done', ev => {
    const d = JSON.parse(ev.data);
    clearModel();
    d.bricks.forEach(b => addBrick(b, false));
    scores = d.scores;
    current = { ...d, prompt };
    shapes = d.shapes || [];
    setWheels(d.wheels || []);
    rebuildMeshes();
    syncDetailButton();
    syncColorButton();
    recolor();
    frameModel();
    setupSteps();
    showStats({ n: d.bricks.length, time: d.time, regen: d.n_regenerations, stable: d.stable });
    setStatus(d.stable ? 'done' : 'doneUnstable', { n: d.n_candidates });
    document.getElementById('exports').hidden = false;
    addHistory(current);
    finish();
  });
  es.addEventListener('error', ev => {
    if (ev.data) setStatus('error', JSON.parse(ev.data), true);
    else setStatus('lost', {}, true);
    finish();
  });
});

document.querySelectorAll('[data-color]').forEach(b => b.addEventListener('click', () => {
  setColorMode(b.dataset.color);
  recolor();
}));

function download(name, data, type) {
  const a = document.createElement('a');
  a.href = typeof data === 'string' && data.startsWith('data:') ? data : URL.createObjectURL(new Blob([data], { type }));
  a.download = name;
  a.click();
}
function slug(s) {
  return s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40) || 'brickwish';
}
document.querySelectorAll('[data-export]').forEach(b => b.addEventListener('click', () => {
  if (!current) return;
  const name = slug(current.prompt);
  // with instructions: one STEP per instruction step (opens step by step in LPub3D, Stud.io, LeoCAD)
  const ldr = (src) => (detail ? src.ldr : src.ldr_plain) || src.ldr;
  if (b.dataset.export === 'ldr') download(name + '.ldr', `0 ${current.prompt}\n0 Name: ${name}.ldr\n0 Author: BrickWish\n`
                                                         + ldr(guide || current), 'text/plain');
  if (b.dataset.export === 'txt') download(name + '.txt', current.txt, 'text/plain');
  if (b.dataset.export === 'png') { camera.clearViewOffset(); renderer.render(scene, camera); download(name + '.png', canvas.toDataURL('image/png')); resize(); }
}));

document.getElementById('guide-btn').addEventListener('click', () => {
  if (!current || !guide) return;
  localStorage.setItem('brickwish-guide', JSON.stringify({ prompt: current.prompt, english: current.english, bricks: current.bricks,
                                                          shapes: bricks.map((b, i) => shapeOf(i)), wheels,
                                                          steps: guide.steps, stable: current.stable }));
  open('/static/guide.html', '_blank');
});

// ---------------- history (kept in localStorage) ----------------
const HKEY = 'brickwish-history-v1';
let history = JSON.parse(localStorage.getItem(HKEY) || localStorage.getItem('brickgpt-history-v1') || '[]');  // the second key is from before the renaming

function renderHistory() {
  const ol = document.getElementById('history');
  if (!history.length) { ol.innerHTML = `<li class="empty">${t('historyEmpty')}</li>`; return; }
  ol.innerHTML = '';
  history.forEach((h, i) => {
    const li = document.createElement('li');
    const b = document.createElement('button');
    b.type = 'button';
    b.innerHTML = `<span></span><span class="count">${t('historyCount', { n: h.bricks.length, stable: h.stable })}</span>`;
    b.firstChild.textContent = h.prompt;
    b.onclick = () => loadHistory(i);
    li.appendChild(b);
    ol.appendChild(li);
  });
}

function addHistory(entry) {
  history.unshift({ prompt: entry.prompt, bricks: entry.bricks, scores: entry.scores, txt: entry.txt, ldr: entry.ldr, picture: entry.picture, english: entry.english,
                    ldr_plain: entry.ldr_plain, shapes: entry.shapes, wheels: entry.wheels, stable: entry.stable, time: entry.time, n_regenerations: entry.n_regenerations });
  history = history.slice(0, 30);
  try { localStorage.setItem(HKEY, JSON.stringify(history)); } catch { history = history.slice(0, 10); }
  renderHistory();
}

function loadHistory(i) {
  const h = history[i];
  clearModel();
  h.bricks.forEach(b => addBrick(b, false));
  scores = h.scores || [];
  current = h;
  shapes = h.shapes || [];
  setWheels(h.wheels || []);
  rebuildMeshes();
  syncDetailButton();
  if (!h.shapes) ensureShapes(h);
  promptEl.value = h.prompt;
  showPicture(h.picture, translation(h.english, h.prompt));
  syncColorButton();
  recolor();
  frameModel();
  setupSteps();
  showStats({ n: h.bricks.length, time: h.time, regen: h.n_regenerations, stable: h.stable });
  setStatus('historyLoaded');
  document.getElementById('exports').hidden = false;
}
renderHistory();

// ---------------- change of language: everything this file has written; the loaded model stays ----------------
onLanguage(() => {
  renderExamples();
  renderModes();
  showGuidance();
  setBuilding(buildBtn.disabled);
  setStatus(...status, statusEl.classList.contains('error'));
  if (stats) showStats(stats);
  if (!pictureEl.hidden) showPicture(pictureEl.querySelector('img').src, pictureEnglish);
  if (steps.length) setStep(+stepRange.value, showAll);
  renderHistory();
});
