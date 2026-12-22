// GNM Body Studio page: a plaster GNM Body you shape with your face and real measurements.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { unpack } from './protocol.js';
import { addStudioLights, makeRenderer } from './head.js';
import { DISCORD_URL } from './config.js';

const $ = (id) => document.getElementById(id);
const REGION_COLORS = ['#f2ede3', '#ebe6dc', '#3557d6', '#0b1446', '#f4efe2', '#6e4c55'];
const TARGETS = {
  unreal: { format: 'fbx', pose: 'A', names: 'mixamo', note: 'FBX in A-pose, like Unreal\u2019s mannequin. Import with Skeletal Mesh on.' },
  unity: { format: 'fbx', pose: 'T', names: 'mixamo', note: 'FBX in T-pose. Set Rig to Humanoid in Unity\u2019s import settings.' },
  blender: { format: 'glb', pose: 'A', names: 'mixamo', note: 'GLB with the rig and 68 face shape keys. File, Import, glTF.' },
  other: { format: 'glb', pose: 'A', names: 'mixamo', note: 'GLB works almost everywhere. OBJ is the mesh only.' },
};

// ------------------------------------------------------------------ viewer

const canvas = $('body');
const renderer = makeRenderer(canvas);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(26, 1, 0.05, 50);
camera.position.set(1.2, 1.15, 4.6);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.enablePan = false;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.6;
controls.target.set(0, 0.9, 0);
addStudioLights(scene);
const floor = new THREE.Mesh(new THREE.CircleGeometry(1.1, 64), new THREE.ShadowMaterial({ opacity: 0.22 }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
scene.children.filter((o) => o.isDirectionalLight).slice(0, 1).forEach((l) => {
  l.castShadow = true;
  l.shadow.mapSize.set(1024, 1024);
  Object.assign(l.shadow.camera, { left: -1.2, right: 1.2, top: 2.2, bottom: -0.2, near: 0.1, far: 8 });
});

let geometry = null;
let mesh = null;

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
  mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, metalness: 0 }));
  mesh.castShadow = true;
  mesh.frustumCulled = false;
  scene.add(mesh);
}

function setVertices(v) {
  geometry.attributes.position.array.set(v);
  geometry.attributes.position.needsUpdate = true;
  geometry.computeVertexNormals();
  let top = 0;
  for (let i = 1; i < v.length; i += 3) top = Math.max(top, v[i]);
  // Keep the whole body in frame, sitting a little high so the chips below stay clear.
  controls.target.y = top * 0.44;
  const dir = camera.position.clone().sub(controls.target).normalize();
  camera.position.copy(controls.target).addScaledVector(dir, top * 2.85);
}

function resize() {
  const r = canvas.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvas);
(function loop() {
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
})();
canvas.addEventListener('pointerdown', () => { controls.autoRotate = false; });
canvas.addEventListener('dblclick', () => { controls.autoRotate = true; });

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
  for (const [key, cm] of Object.entries(header.sliders)) {
    const row = sliders[key];
    if (row && document.activeElement !== row.input) row.input.value = cm;
    if (row) row.value.textContent = `${Math.round(cm)} cm`;
  }
  $('stats').textContent = `${header.sliders.height.toFixed(0)} cm tall, 64 joints, 68 face shapes`;
  $('likeness-row').hidden = !header.face;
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

function status(text) {
  $('view-status').textContent = text;
  if (text) setTimeout(() => { if ($('view-status').textContent === text) $('view-status').textContent = ''; }, 4000);
}

function setChecked(group, attr, value) {
  for (const b of group.querySelectorAll('button')) b.setAttribute('aria-checked', String(b.dataset[attr] === value));
}

// ------------------------------------------------------------------ body sliders

const sliders = {};

function buildSliders(specs) {
  const box = $('sliders');
  for (const s of specs) {
    const row = document.createElement('label');
    row.className = 'slider';
    row.innerHTML = '<span class="s-label"></span><span class="s-value"></span><input type="range" step="0.5">';
    row.querySelector('.s-label').textContent = s.label;
    const input = row.querySelector('input');
    input.min = s.min;
    input.max = s.max;
    input.addEventListener('input', () => {
      sliders[s.key].value.textContent = `${Math.round(input.value)} cm`;
      post('/api/body/slider', { key: s.key, value: Number(input.value) });
    });
    box.append(row);
    sliders[s.key] = { input, value: row.querySelector('.s-value') };
  }
}

// ------------------------------------------------------------------ face

const photos = [];
let stream = null;

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 960, facingMode: 'user' }, audio: false });
  } catch {
    status('Camera access was blocked. Allow it from the address bar, or add photos instead.');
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
  $('use-camera').textContent = 'Use camera';
}

async function snap() {
  const v = $('cam-video');
  const c = document.createElement('canvas');
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.92));
  addPhotos([new File([blob], `camera-${photos.length + 1}.jpg`, { type: 'image/jpeg' })]);
}

async function addPhotos(files) {
  for (const f of files) if (f.type.startsWith('image/')) photos.push(f);
  photos.splice(0, Math.max(0, photos.length - 3));  // keep the latest three
  $('shots').replaceChildren(...photos.map((f) => {
    const img = new Image();
    img.src = URL.createObjectURL(f);
    img.alt = 'Face photo';
    return img;
  }));
  await matchFace();
}

async function matchFace() {
  if (!photos.length) return;
  status('Reading your face');
  const form = new FormData();
  photos.forEach((f) => form.append('photo', f, f.name));
  try {
    const r = await call('/api/body/face', { method: 'POST', body: form });
    apply(r);
    const m = r.header.match;
    status(m && m.used < m.photos ? `Face matched from ${m.used} of ${m.photos} photos` : '');
  } catch (err) {
    status(err.message);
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
  const fmt = $('format').value.toUpperCase();
  const target = $('target').querySelector('[aria-checked="true"]').textContent;
  $('export').textContent = target === 'Other' ? `Export ${fmt}` : `Export ${fmt} for ${target}`;
  $('blendshapes').disabled = $('format').value === 'obj';
}

async function doExport() {
  const fmt = $('format').value;
  const q = new URLSearchParams({ format: fmt, pose: $('export-pose').value, names: $('names').value,
    blendshapes: $('blendshapes').checked ? '1' : '0', name: 'my-gnm-body' });
  const btn = $('export');
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = fmt === 'fbx' ? 'Building FBX with Blender' : 'Building';
  try {
    const res = await fetch(`/api/body/export?${q}`);
    if (!res.ok) throw new Error((await res.json()).error || 'Export failed');
    const url = URL.createObjectURL(await res.blob());
    const a = Object.assign(document.createElement('a'), { href: url, download: `my-gnm-body.${fmt}` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    $('export-note').textContent = `Saved my-gnm-body.${fmt} to your downloads.`;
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
$('random-face').addEventListener('click', () => { photos.length = 0; $('shots').replaceChildren(); post('/api/body/action', { action: 'random_face' }); });
$('random-body').addEventListener('click', () => post('/api/body/action', { action: 'random_body' }));
$('reset').addEventListener('click', () => { photos.length = 0; $('shots').replaceChildren(); post('/api/body/action', { action: 'reset' }); });
$('likeness').addEventListener('input', () => {
  $('likeness-value').textContent = `${$('likeness').value}%`;
  post('/api/body/action', { action: 'strength', value: Number($('likeness').value) / 100 });
});
for (const b of $('pose').querySelectorAll('button')) {
  b.addEventListener('click', () => post('/api/body/action', { action: 'pose', value: b.dataset.pose }));
}
for (const b of $('target').querySelectorAll('button')) b.addEventListener('click', () => setTarget(b.dataset.target));
for (const id of ['format', 'export-pose', 'names']) $(id).addEventListener('change', updateExportLabel);
$('export').addEventListener('click', doExport);
// Drop photos anywhere.
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); addPhotos([...e.dataTransfer.files]); });

if (DISCORD_URL) {
  $('discord').href = DISCORD_URL;
  $('discord').hidden = false;
}

(async function boot() {
  try {
    const { header, blobs } = await call('/api/body/topology');
    buildBody(blobs);
    buildSliders(header.specs);
    const chips = $('expressions');
    for (const name of header.expressions) {
      const b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('role', 'radio');
      b.dataset.expr = name;
      b.textContent = name[0].toUpperCase() + name.slice(1);
      b.addEventListener('click', () => post('/api/body/action', { action: 'expression', value: name }));
      chips.append(b);
    }
    setTarget('unreal');
    apply(await call('/api/body/mesh'));
    status('');
    document.body.dataset.busy = '0';
  } catch (err) {
    status(`The studio did not start: ${err.message}`);
  }
})();
