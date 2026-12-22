// GNM Body Studio page: a plaster GNM Body you shape with your face and real measurements.
// The camera directs itself: face work frames the head, body work frames the whole body, and
// the slider you touch draws its tape measure on the body.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { unpack } from './protocol.js';
import { addStudioLights, makeRenderer } from './head.js';
import { DISCORD_URL } from './config.js';

const $ = (id) => document.getElementById(id);
const REGION_COLORS = ['#f2ede3', '#ebe6dc', '#3557d6', '#0b1446', '#f4efe2', '#6e4c55'];
const TAPE_COLOR = new THREE.Color().setStyle('#f4b33f', THREE.SRGBColorSpace);
const TARGETS = {
  unreal: { format: 'fbx', pose: 'A', names: 'mixamo', note: 'Import into Unreal with Skeletal Mesh on.' },
  unity: { format: 'fbx', pose: 'T', names: 'mixamo', note: 'In Unity, set Rig to Humanoid on import.' },
  blender: { format: 'glb', pose: 'A', names: 'mixamo', note: 'In Blender: File, Import, glTF.' },
  other: { format: 'glb', pose: 'A', names: 'mixamo', note: 'GLB opens almost anywhere. OBJ is the mesh alone.' },
};
const LABELS = {};

// ------------------------------------------------------------------ viewer

const canvas = $('body');
const renderer = makeRenderer(canvas);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(26, 1, 0.05, 50);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.enablePan = true;  // right-drag, or Shift-drag
controls.screenSpacePanning = true;
controls.minDistance = 0.4;
controls.maxDistance = 9;
addStudioLights(scene);
scene.children.filter((o) => o.isDirectionalLight).slice(0, 1).forEach((l) => {
  l.castShadow = true;
  l.shadow.mapSize.set(1024, 1024);
  Object.assign(l.shadow.camera, { left: -1.2, right: 1.2, top: 2.2, bottom: -0.2, near: 0.1, far: 8 });
});
const floor = new THREE.Mesh(new THREE.CircleGeometry(1.1, 64), new THREE.ShadowMaterial({ opacity: 0.22 }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

let geometry = null;
let bodyMesh = null;
let wire = null;
let bodyTop = 1.71;
const headCenter = new THREE.Vector3(0, 1.6, 0);

function buildBody(topo) {
  const count = topo.region.length;
  geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
  position.setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('position', position);
  geometry.setIndex(new THREE.BufferAttribute(topo.triangles, 1));
  const colors = new Float32Array(count * 3);
  const palette = REGION_COLORS.map((c) => new THREE.Color(c));
  for (let i = 0; i < count; i++) palette[topo.region[i]].toArray(colors, i * 3);
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  bodyMesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.8, metalness: 0,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,  // lets the polygon lines sit on top
  }));
  bodyMesh.castShadow = true;
  bodyMesh.frustumCulled = false;
  scene.add(bodyMesh);
  // GNM's own quads as lines, sharing the body's vertex buffer so they follow every change.
  const wg = new THREE.BufferGeometry();
  wg.setAttribute('position', position);
  wg.setIndex(new THREE.BufferAttribute(topo.edges, 1));
  wire = new THREE.LineSegments(wg, new THREE.LineBasicMaterial({ transparent: true }));
  wire.frustumCulled = false;
  wire.visible = false;
  scene.add(wire);
}

const LOOKS = ['plaster', 'polygons', 'wire'];
let look = 'plaster';
function setLook(next) {
  look = next;
  setChecked($('look'), 'look', next);
  wire.visible = next !== 'plaster';
  if (next === 'polygons') wire.material.color.set('#1b3bb8'), wire.material.opacity = 0.5;
  else wire.material.color.set('#f2ede3'), wire.material.opacity = 0.62;
  // Wire: the body still hides the lines behind it, it just draws no colour of its own.
  bodyMesh.material.colorWrite = next !== 'wire';
  bodyMesh.castShadow = next !== 'wire';
  floor.visible = next !== 'wire';
}

function setVertices(v) {
  geometry.attributes.position.array.set(v);
  geometry.attributes.position.needsUpdate = true;
  geometry.computeVertexNormals();
  let top = 0;
  for (let i = 1; i < v.length; i += 3) top = Math.max(top, v[i]);
  bodyTop = top;
  let x = 0, z = 0, n = 0;
  for (let i = 0; i < v.length; i += 3) {
    if (v[i + 1] > top - 0.24) { x += v[i]; z += v[i + 2]; n++; }
  }
  headCenter.set(x / n, top - 0.125, z / n + 0.01);
  aim();
}

// ------------------------------------------------------------------ directed camera
// While "auto", the camera eases toward a framing: a slow turntable for the body, a gentle sway
// for the face. Dragging hands it to you; double-click (or the Body/Face buttons) hands it back.

const rig = { theta: 0.5, phi: 0.12, radius: 5, target: new THREE.Vector3(0, 0.85, 0) };
const want = { phi: 0.1, radius: 4.3, target: new THREE.Vector3(0, 0.8, 0) };
let view = 'body';
let auto = true;
let clock = 0;

function aim() {
  if (view === 'face') {
    want.target.copy(headCenter).add(new THREE.Vector3(0, -0.04, 0));
    want.radius = 1.2;
    want.phi = 0.05;
  } else {
    want.target.set(0, bodyTop * 0.48, 0);
    want.radius = bodyTop * 2.45;
    want.phi = 0.1;
  }
}

function takeBack() {
  const off = camera.position.clone().sub(controls.target);
  rig.radius = off.length();
  rig.theta = Math.atan2(off.x, off.z);
  rig.phi = Math.asin(THREE.MathUtils.clamp(off.y / rig.radius, -1, 1));
  rig.target.copy(controls.target);
  auto = true;
}

function setView(next) {
  if (!auto) takeBack();
  if (next === 'face' && view !== 'face') rig.theta = Math.atan2(Math.sin(rig.theta), Math.cos(rig.theta));
  if (next === 'face' && tape.key) hideTape(0);
  view = next;
  document.body.dataset.view = next;
  setChecked($('views'), 'view', next);
  $('source').hidden = !(next === 'face' && photos.length);
  aim();
}

function updateCamera(dt) {
  clock += dt;
  if (!auto) { controls.update(); return; }
  const k = 1 - Math.exp(-dt * 3);
  rig.target.lerp(want.target, k);
  rig.radius += (want.radius - rig.radius) * k;
  rig.phi += (want.phi - rig.phi) * k;
  if (view === 'face') rig.theta += (0.4 * Math.sin(clock * 0.32) - rig.theta) * k;
  else rig.theta += dt * (tape.key ? 0.025 : 0.07);
  const c = Math.cos(rig.phi);
  camera.position.set(Math.sin(rig.theta) * c, Math.sin(rig.phi), Math.cos(rig.theta) * c)
    .multiplyScalar(rig.radius).add(rig.target);
  camera.lookAt(rig.target);
  controls.target.copy(rig.target);
}

canvas.addEventListener('pointerdown', () => { auto = false; });
window.studio = { camera, controls, rig, release: () => { auto = false; } };  // for scripted shots
canvas.addEventListener('wheel', () => { auto = false; }, { passive: true });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('dblclick', () => setView(view));

// ------------------------------------------------------------------ tape measure

const tape = { key: null, guides: {}, group: new THREE.Group(), hideTimer: 0, value: 0 };
scene.add(tape.group);
const tapeFront = new THREE.MeshBasicMaterial({ color: TAPE_COLOR });
const tapeThrough = new THREE.MeshBasicMaterial({ color: TAPE_COLOR, transparent: true, opacity: 0.3, depthTest: false, depthWrite: false });
const tapeOnTop = new THREE.MeshBasicMaterial({ color: TAPE_COLOR, depthTest: false, depthWrite: false });
const tapeAnchor = new THREE.Vector3();

function tube(points, closed, material) {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)), closed, 'catmullrom', 0.1);
  const segs = closed ? 120 : Math.max(8, points.length * 16);
  const m = new THREE.Mesh(new THREE.TubeGeometry(curve, segs, 0.0055, 8, closed), material);
  m.renderOrder = material.depthTest ? 1 : 2;
  return m;
}

function drawTape() {
  for (const m of tape.group.children) m.geometry.dispose();
  tape.group.clear();
  const g = tape.key && tape.guides[tape.key];
  if (!g) return;
  for (const ring of g.rings || []) {
    tape.group.add(tube(ring, true, tapeFront));    // the side facing you, solid
    tape.group.add(tube(ring, true, tapeThrough));  // the far side, faintly through the body
  }
  for (const line of g.lines || []) tape.group.add(tube(line, false, tapeOnTop));
  tapeAnchor.set(...g.anchor);
}

function showTape(key, value) {
  clearTimeout(tape.hideTimer);
  if (tape.key !== key) {
    for (const row of Object.values(sliders)) row.el.classList.toggle('active', row.key === key);
    tape.key = key;
    $('tape-name').textContent = LABELS[key];
    drawTape();
  }
  if (view !== 'body') setView('body');
  $('tape-val').textContent = Math.round(value);
  $('tape').classList.add('on');
}

function hideTape(delay = 1400) {
  clearTimeout(tape.hideTimer);
  tape.hideTimer = setTimeout(() => {
    $('tape').classList.remove('on');
    for (const row of Object.values(sliders)) row.el.classList.remove('active');
    tape.key = null;
    drawTape();
  }, delay);
}

const projected = new THREE.Vector3();
function placeTape() {
  if (!tape.key) return;
  const rect = canvas.getBoundingClientRect();
  projected.copy(tapeAnchor).project(camera);
  const x = (projected.x * 0.5 + 0.5) * rect.width;
  const y = (-projected.y * 0.5 + 0.5) * rect.height;
  const center = controls.target.clone().project(camera);
  const left = projected.x < center.x;  // put the label on the outside of the body
  const el = $('tape');
  const w = el.offsetWidth, h = el.offsetHeight;
  const px = THREE.MathUtils.clamp(left ? x - w - 28 : x + 28, 12, rect.width - w - 12);
  const py = THREE.MathUtils.clamp(y - h / 2, 40, rect.height - h - 90);
  el.style.transform = `translate(${px}px, ${py}px)`;
}

// ------------------------------------------------------------------ frame loop

function resize() {
  const r = canvas.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvas);
let last = performance.now();
(function loop(now) {
  const dt = Math.min(0.05, ((now ?? last) - last) / 1000);
  last = now ?? last;
  updateCamera(dt);
  renderer.render(scene, camera);
  placeTape();
  requestAnimationFrame(loop);
})();

// ------------------------------------------------------------------ server

let busy = false;
let pending = null;

async function call(path, init) {
  const res = await fetch(path, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try { msg = (await res.json()).error || msg; } catch {}
    throw new Error(msg);
  }
  return unpack(await res.arrayBuffer());
}

function apply({ header, blobs }) {
  setVertices(blobs.vertices);
  tape.guides = header.guides || {};
  if (tape.key) drawTape();
  for (const [key, cm] of Object.entries(header.sliders)) {
    const row = sliders[key];
    if (!row) continue;
    if (document.activeElement !== row.input) row.input.value = cm;
    row.value.textContent = `${Math.round(cm)} cm`;
  }
  $('stats').textContent = `${header.sliders.height.toFixed(0)} cm tall, 64 joints, 68 face shapes`;
  $('likeness-row').hidden = !header.face;
  $('face-note').hidden = header.face;
  setChecked($('pose'), 'pose', header.pose);
  setChecked($('expressions'), 'expr', header.expression);
}

async function post(path, body) {
  const json = JSON.stringify(body);
  if (busy) { pending = [path, json]; return; }  // latest request wins while one is in flight
  busy = true;
  try {
    apply(await call(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: json }));
  } catch (err) {
    status(err.message);
  } finally {
    busy = false;
    if (pending) {
      const [p, j] = pending;
      pending = null;
      post(p, JSON.parse(j));
    }
  }
}

function status(text, sticky = false) {
  $('view-status').textContent = text;
  if (text && !sticky) setTimeout(() => { if ($('view-status').textContent === text) $('view-status').textContent = ''; }, 4000);
}

function setChecked(group, attr, value) {
  for (const b of group.querySelectorAll('button')) b.setAttribute('aria-checked', String(b.dataset[attr] === value));
}

// ------------------------------------------------------------------ body sliders

const sliders = {};

function buildSliders(specs) {
  const box = $('sliders');
  for (const s of specs) {
    LABELS[s.key] = s.label;
    const row = document.createElement('label');
    row.className = 'slider';
    row.innerHTML = '<span class="s-label"></span><span class="s-value"></span><input type="range" step="0.5">';
    row.querySelector('.s-label').textContent = s.label;
    const input = row.querySelector('input');
    input.min = s.min;
    input.max = s.max;
    const value = row.querySelector('.s-value');
    input.addEventListener('input', () => {
      value.textContent = `${Math.round(input.value)} cm`;
      showTape(s.key, Number(input.value));
      post('/api/body/slider', { key: s.key, value: Number(input.value) });
    });
    input.addEventListener('pointerdown', () => showTape(s.key, Number(input.value)));
    input.addEventListener('focus', () => showTape(s.key, Number(input.value)));
    for (const ev of ['pointerup', 'blur', 'change']) input.addEventListener(ev, () => hideTape());
    row.addEventListener('pointerenter', () => { if (!tape.key || tape.key === s.key) showTape(s.key, Number(input.value)); });
    row.addEventListener('pointerleave', () => { if (document.activeElement !== input) hideTape(600); });
    box.append(row);
    sliders[s.key] = { key: s.key, el: row, input, value };
  }
}

// ------------------------------------------------------------------ face

const photos = [];
let stream = null;

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 960, facingMode: 'user' }, audio: false });
  } catch {
    status('Camera access was blocked. Allow it in the address bar, or add photos instead.');
    return;
  }
  $('cam-video').srcObject = stream;
  await $('cam-video').play();
  $('cam').hidden = false;
  $('use-camera').textContent = 'Close camera';
}

function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $('cam').hidden = true;
  $('use-camera').textContent = 'Camera';
}

async function snap() {
  const v = $('cam-video');
  const c = document.createElement('canvas');
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);  // unmirrored: the face as others see it, like the 3D head
  const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.92));
  addPhotos([new File([blob], `camera-${photos.length + 1}.jpg`, { type: 'image/jpeg' })]);
}

const HEIC = /\.(heic|heif)$/i;

// Chrome cannot show iPhone HEIC photos, so the server turns them into JPEGs first.
async function viewable(f) {
  if (!HEIC.test(f.name) && !/hei[cf]/.test(f.type)) return f;
  const res = await fetch('/api/image/preview', { method: 'POST', body: f });
  if (!res.ok) throw new Error((await res.json()).error || 'That photo could not be read.');
  return new File([await res.blob()], f.name.replace(HEIC, '.jpg'), { type: 'image/jpeg' });
}

async function addPhotos(files) {
  const picked = [...files].filter((f) => f.type.startsWith('image/') || HEIC.test(f.name));
  if (!picked.length) return;
  if (picked.some((f) => HEIC.test(f.name))) status('Opening your iPhone photo', true);
  try {
    for (const f of picked) photos.push(await viewable(f));
  } catch (err) {
    status(err.message);
    return;
  }
  photos.splice(0, Math.max(0, photos.length - 3));  // keep the latest three
  const urls = photos.map((f) => URL.createObjectURL(f));
  $('shots').replaceChildren(...urls.map((u) => Object.assign(new Image(), { src: u, alt: 'Face photo' })));
  $('source-img').src = urls[urls.length - 1] || '';
  await matchFace();
}

function clearPhotos() {
  if (refineJob) { refineJob = 0; status(''); }
  photos.length = 0;
  $('shots').replaceChildren();
  $('source').hidden = true;
}

async function matchFace() {
  if (!photos.length) return;
  setView('face');
  status('Reading your face', true);
  const form = new FormData();
  photos.forEach((f) => form.append('photo', f, f.name));
  try {
    const r = await call('/api/body/face', { method: 'POST', body: form });
    apply(r);
    setView('face');
    const m = r.header.match;
    if (m && m.refine) refine(m.refine, m.used < m.photos ? ` (${m.used} of ${m.photos} photos had a face)` : '');
    else status('');
  } catch (err) {
    status(err.message);
  }
}

// The quick preview lands in about a second; Google's full fitter follows in about 20.
let refineJob = 0;
async function refine(job, note) {
  refineJob = job;
  const t0 = performance.now();
  const tick = setInterval(() => {
    if (refineJob === job) status(`Refining your face, ${Math.round((performance.now() - t0) / 1000)} s${note}`, true);
  }, 250);
  try {
    const r = await call(`/api/body/face/refined?job=${job}`);
    if (refineJob !== job) return;
    apply(r);
    status('Face refined');
  } catch (err) {
    if (refineJob === job && err.message !== 'superseded') status(err.message);
  } finally {
    clearInterval(tick);
    if (refineJob === job) refineJob = 0;
  }
}

// ------------------------------------------------------------------ export

function setTarget(key) {
  const t = TARGETS[key];
  setChecked($('target'), 'target', key);
  $('format').value = t.format;
  $('export-pose').value = t.pose;
  $('names').value = t.names;
  $('export-note').textContent = t.note;
  updateExportLabel();
}

function updateExportLabel() {
  const fmt = $('format').value;
  const target = $('target').querySelector('[aria-checked="true"]').textContent;
  $('export').textContent = target === 'Other' ? `Export ${fmt.toUpperCase()}` : `Export for ${target}`;
  $('blendshapes').disabled = fmt === 'obj';
  const parts = [fmt === 'obj' ? 'OBJ, mesh only' : `${fmt.toUpperCase()}, rigged`, $('export-pose').selectedOptions[0].textContent];
  if (fmt !== 'obj') {
    parts.push(`${$('names').selectedOptions[0].textContent} bones`);
    if ($('blendshapes').checked) parts.push('68 face shapes');
  }
  $('opt-summary').textContent = parts.join(', ');
}

async function doExport() {
  const fmt = $('format').value;
  const q = new URLSearchParams({ format: fmt, pose: $('export-pose').value, names: $('names').value,
    blendshapes: $('blendshapes').checked ? '1' : '0', name: 'my-gnm-body' });
  const btn = $('export');
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = fmt === 'fbx' ? 'Building the FBX' : 'Building';
  try {
    const res = await fetch(`/api/body/export?${q}`);
    if (!res.ok) throw new Error((await res.json()).error || 'Export failed');
    const url = URL.createObjectURL(await res.blob());
    Object.assign(document.createElement('a'), { href: url, download: `my-gnm-body.${fmt}` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    $('export-note').textContent = `Saved my-gnm-body.${fmt} to Downloads.`;
  } catch (err) {
    $('export-note').textContent = err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
}

// ------------------------------------------------------------------ wiring

$('use-camera').addEventListener('click', () => (stream ? stopCamera() : startCamera()));
$('snap').addEventListener('click', snap);
$('add-photos').addEventListener('click', () => $('photo-files').click());
$('photo-files').addEventListener('change', () => { addPhotos([...$('photo-files').files]); $('photo-files').value = ''; });
$('random-face').addEventListener('click', () => { clearPhotos(); setView('face'); post('/api/body/action', { action: 'random_face' }); });
$('random-body').addEventListener('click', () => { setView('body'); post('/api/body/action', { action: 'random_body' }); });
$('reset').addEventListener('click', () => { clearPhotos(); setView('body'); post('/api/body/action', { action: 'reset' }); });
$('likeness').addEventListener('input', () => {
  $('likeness-value').textContent = `${$('likeness').value}%`;
  if (view !== 'face') setView('face');
  post('/api/body/action', { action: 'strength', value: Number($('likeness').value) / 100 });
});
for (const b of $('pose').querySelectorAll('button')) {
  b.addEventListener('click', () => { setView('body'); post('/api/body/action', { action: 'pose', value: b.dataset.pose }); });
}
for (const b of $('views').querySelectorAll('button')) b.addEventListener('click', () => setView(b.dataset.view));
for (const b of $('look').querySelectorAll('button')) b.addEventListener('click', () => setLook(b.dataset.look));
for (const b of $('target').querySelectorAll('button')) b.addEventListener('click', () => setTarget(b.dataset.target));
for (const id of ['format', 'export-pose', 'names', 'blendshapes']) $(id).addEventListener('change', updateExportLabel);
$('export').addEventListener('click', doExport);
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); addPhotos([...e.dataTransfer.files]); });

// Recording keys: H hides everything but the body, F frames the face, B the whole body.
addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  if (k === 'h') document.body.toggleAttribute('data-clean');
  else if (k === 'f') setView('face');
  else if (k === 'b') setView('body');
  else if (k === 'w') setLook(LOOKS[(LOOKS.indexOf(look) + 1) % LOOKS.length]);
});

if (DISCORD_URL) {
  $('discord').href = DISCORD_URL;
  $('discord').hidden = false;
}

(async function boot() {
  try {
    const { header, blobs } = await call('/api/body/topology');
    buildBody(blobs);
    buildSliders(header.specs);
    for (const name of header.expressions) {
      const b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('role', 'radio');
      b.dataset.expr = name;
      b.textContent = name[0].toUpperCase() + name.slice(1);
      b.addEventListener('click', () => { setView('face'); post('/api/body/action', { action: 'expression', value: name }); });
      $('expressions').append(b);
    }
    setTarget('unreal');
    apply(await call('/api/body/mesh'));
    rig.target.copy(want.target);
    rig.radius = want.radius * 1.12;  // settle in from a touch further out
    status('');
    document.body.dataset.busy = '0';
  } catch (err) {
    status(`The studio did not start: ${err.message}`, true);
  }
})();
