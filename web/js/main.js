import { unpack } from './protocol.js';
import { Studio } from './studio.js';
import { Comp } from './comp.js';
import { Readout } from './readout.js';

const $ = (id) => document.getElementById(id);
const body = document.body;
const stageEl = $('stage');
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

const studio = new Studio($('studio'));
const comp = new Comp($('comp'));
const readout = new Readout($('bars'));
const frameCanvas = $('frame');
const frameCtx = frameCanvas.getContext('2d');

const state = {
  ws: null,
  streaming: false,
  encoding: false,
  nextId: 1,
  lastAck: 0,
  bitmaps: new Map(), // frame id -> full-res ImageBitmap shown when its result returns
  mirror: true,
  split: 0.5,
  sweep: false,
  learned: false,
  faceSeen: false,
  lastBitmap: null,
  source: 'camera', // camera | file
  fit: 'cover', // the camera fills the stage; a file is letterboxed so the preview matches the render
  pumpToken: 0,
  cameraVideo: null,
  fileVideo: null,
  file: null,
  job: null,
};

// ------------------------------------------------------------------ layout

function layoutStudio() {
  const portrait = innerWidth <= innerHeight;
  if (portrait) studio.layout(0, -0.31, 0.24);
  else studio.layout(-0.25, -0.17, 0.36);  // the left half of the start screen; Body Studio has the right
}

function layoutStage() {
  const r = stageEl.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio, 2);
  frameCanvas.width = Math.round(r.width * dpr);
  frameCanvas.height = Math.round(r.height * dpr);
  comp.resize(r.width, r.height);
  if (state.lastBitmap) drawFrame(state.lastBitmap);
}

addEventListener('resize', layoutStudio);
new ResizeObserver(layoutStage).observe(stageEl);

// ------------------------------------------------------------------ split

function setSplit(v) {
  state.split = Math.min(1, Math.max(0, v));
  document.documentElement.style.setProperty('--split', state.split.toFixed(4));
  stageEl.classList.toggle('a-hidden', state.split < 0.12);
  stageEl.classList.toggle('b-hidden', state.split > 0.88);
  $('split').setAttribute('aria-valuenow', String(Math.round(state.split * 100)));
  if (state.source === 'file') {
    const a = Math.round(frameSplit() * 100);
    $('split-readout').textContent = `A ${a}%, B ${100 - a}%`;
  }
}

// The split as a fraction of the video frame's width (the stage letterboxes files).
function frameSplit() {
  const v = state.fileVideo;
  if (!v || !v.videoWidth) return state.split;
  const r = stageEl.getBoundingClientRect();
  const scale = Math.min(r.width / v.videoWidth, r.height / v.videoHeight);
  const fw = v.videoWidth * scale;
  const ox = (r.width - fw) / 2;
  return Math.min(1, Math.max(0, (state.split * r.width - ox) / fw));
}

let dragging = false;
stageEl.addEventListener('pointerdown', (e) => {
  if (body.dataset.source === 'result' || body.dataset.source === 'rendering') return;
  if (state.sweep) toggleSweep(false);
  dragging = true;
  stageEl.classList.add('dragging');
  stageEl.setPointerCapture(e.pointerId);
  splitFromPointer(e);
});
stageEl.addEventListener('pointermove', (e) => { if (dragging) splitFromPointer(e); });
const endDrag = () => { dragging = false; stageEl.classList.remove('dragging'); };
stageEl.addEventListener('pointerup', endDrag);
stageEl.addEventListener('pointercancel', endDrag);
stageEl.addEventListener('dblclick', () => setSplit(0.5));

function splitFromPointer(e) {
  const r = stageEl.getBoundingClientRect();
  setSplit((e.clientX - r.left) / r.width);
}

function toggleSweep(on = !state.sweep) {
  state.sweep = on;
  $('sweep').setAttribute('aria-pressed', String(on));
  if (on) {
    const t0 = performance.now();
    const start = state.split;
    const phase = Math.asin(Math.max(-1, Math.min(1, (start - 0.5) / 0.4)));
    const tick = (now) => {
      if (!state.sweep) return;
      setSplit(0.5 + 0.4 * Math.sin(phase + (now - t0) / 1400));
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}

// ------------------------------------------------------------------ server

async function loadTopology() {
  const res = await fetch('/topology');
  if (!res.ok) throw new Error(`topology ${res.status}`);
  const { header, blobs } = unpack(await res.arrayBuffer());
  studio.setTopology(blobs);
  comp.setTopology(blobs);
  readout.setNames(header.openxrNames);
}

function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { notice(''); state.lastAck = state.nextId - 1; };
  ws.onmessage = (e) => onResult(unpack(e.data));
  ws.onclose = (e) => {
    state.ws = null;
    if (e.code === 4000) {
      notice('GNM Live is open in another tab. Reload this page to use it here.');
      return;
    }
    if (state.streaming) notice('Lost the GNM server. Start it again with ./run.sh; this page reconnects on its own.');
    setTimeout(connect, 1500);
  };
  state.ws = ws;
}

function onResult({ header, blobs }) {
  state.lastAck = Math.max(state.lastAck, header.id);
  if (body.dataset.source === 'rendering' || body.dataset.source === 'result') return;
  $('fps').textContent = Math.round(header.fps);
  const t = header.timings || {};
  $('ms').textContent = Math.round(Object.values(t).reduce((a, b) => a + b, 0));

  // Show exactly the frame this result was computed from, so the comp cannot drift.
  const bitmap = state.bitmaps.get(header.id);
  for (const [id, b] of state.bitmaps) {
    if (id < header.id) { b.close(); state.bitmaps.delete(id); }
  }
  if (bitmap) {
    state.bitmaps.delete(header.id);
    state.lastBitmap?.close();
    state.lastBitmap = bitmap;
    drawFrame(bitmap);
  }
  if (state.debug && blobs.landmarks) {
    drawLandmarks(blobs.landmarks, header.width, header.height, '#ffd54a');
  }
  comp.update(header, blobs);

  if (!header.face) {
    readout.lost();
    status(state.faceSeen ? 'Face lost, looking again' : 'Looking for a face');
    return;
  }
  state.faceSeen = true;
  body.dataset.phase = 'live';
  status('');
  readout.push(blobs.openxr);
  learning(header.identityProgress);
}

function fitScale(W, H, w, h) {
  return state.fit === 'contain' ? Math.min(W / w, H / h) : Math.max(W / w, H / h);
}

function drawFrame(bitmap) {
  const W = frameCanvas.width;
  const H = frameCanvas.height;
  const scale = fitScale(W, H, bitmap.width, bitmap.height);
  const w = bitmap.width * scale;
  const h = bitmap.height * scale;
  frameCtx.setTransform(1, 0, 0, 1, 0, 0);
  frameCtx.clearRect(0, 0, W, H);
  if (state.mirror) frameCtx.setTransform(-1, 0, 0, 1, W, 0);
  frameCtx.drawImage(bitmap, (W - w) / 2, (H - h) / 2, w, h);
}

// Debug overlay (D): the landmarks this frame's pose was fitted to.
function drawLandmarks(lm, srcW, srcH, color) {
  const W = frameCanvas.width;
  const H = frameCanvas.height;
  const scale = fitScale(W, H, srcW, srcH);
  frameCtx.setTransform(1, 0, 0, 1, 0, 0);
  frameCtx.fillStyle = color;
  for (let i = 0; i < lm.length; i += 2) {
    let x = (lm[i] - srcW / 2) * scale + W / 2;
    const y = (lm[i + 1] - srcH / 2) * scale + H / 2;
    if (state.mirror) x = W - x;
    frameCtx.fillRect(x - 1.5, y - 1.5, 3, 3);
  }
}

// ------------------------------------------------------------------ learning moment

const word = $('learning-word');
const fill = $('learning-fill');

function learning(progress) {
  fill.style.transform = `scaleX(${progress})`;
  if (progress < 1) {
    if (state.learned || !body.classList.contains('learning-on')) {
      state.learned = false;
      word.textContent = 'Learning your face';
      body.classList.add('learning-on');
    }
    // The word widens as GNM settles on your shape.
    const wdth = REDUCED ? 80 : 50 + 36 * (1 - Math.pow(1 - progress, 3));
    word.style.fontVariationSettings = `"wdth" ${wdth.toFixed(1)}`;
    return;
  }
  if (!state.learned) {
    state.learned = true;
    word.textContent = 'Face learned';
    word.style.fontVariationSettings = '"wdth" 86';
    clearTimeout(state.learnTimer);
    state.learnTimer = setTimeout(() => body.classList.remove('learning-on'), 1400);
  }
}

// ------------------------------------------------------------------ camera

async function startCamera() {
  const error = $('gate-error');
  error.textContent = '';
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 }, facingMode: 'user' },
      audio: false,
    });
  } catch (e) {
    error.textContent = e.name === 'NotAllowedError'
      ? 'Camera access was blocked. Allow it from the camera icon in the address bar, then try again.'
      : `The camera did not start (${e.name}). Close other apps using it and try again.`;
    return;
  }
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play();
  state.cameraVideo = video;
  useSource('camera');
}

function useSource(source) {
  state.source = source;
  state.streaming = true;
  body.dataset.source = source;
  body.dataset.phase = 'searching';
  state.faceSeen = false;
  studio.stop();
  const file = source === 'file';
  state.mirror = !file;
  state.fit = file ? 'contain' : 'cover';
  comp.setMirror(state.mirror);
  comp.setFit(state.fit);
  $('label-a').textContent = file ? 'Original' : 'Camera';
  $('result').hidden = true;
  $('result').pause();
  $('render-panel').hidden = true;
  for (const b of state.bitmaps.values()) b.close();
  state.bitmaps.clear();
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify({ type: 'reset' }));
  status('Looking for a face');
  layoutStage();
  setSplit(state.split);
  const video = file ? state.fileVideo : state.cameraVideo;
  if (file) video.play().catch(() => {});
  pump(video);
}

function stopPump() { state.pumpToken++; }

// ------------------------------------------------------------------ video files

function openFile(file) {
  if (!file || !file.type.startsWith('video/')) {
    notice('That file is not a video. Choose an MP4 or MOV.');
    setTimeout(() => notice(''), 3200);
    return;
  }
  notice('');
  if (state.fileVideo) URL.revokeObjectURL(state.fileVideo.src);
  const video = document.createElement('video');
  video.muted = true;
  video.loop = true;
  video.playsInline = true;
  video.src = URL.createObjectURL(file);
  state.fileVideo = video;
  state.file = file;
  video.addEventListener('loadedmetadata', () => useSource('file'), { once: true });
}

async function renderVideo() {
  if (!state.file) return;
  stopPump();
  state.fileVideo?.pause();
  body.dataset.source = 'rendering';
  const panel = $('render-panel');
  panel.hidden = false;
  $('render-title').textContent = 'Rendering your video';
  $('render-fill').style.transform = 'scaleX(0)';
  $('render-detail').textContent = 'Uploading the video';
  const form = new FormData();
  form.append('split', frameSplit().toFixed(4));
  form.append('mode', body.dataset.mode);
  form.append('sweep', state.sweep ? '1' : '0');
  form.append('line', '1');
  form.append('video', state.file, state.file.name);
  let res;
  try {
    res = await fetch('/render', { method: 'POST', body: form });
  } catch {
    return renderFailed('The upload did not reach the GNM server. Check it is running, then try again.');
  }
  const job = await res.json();
  if (!res.ok) return renderFailed(job.error || 'The render did not start.');
  state.job = job.id;
  pollRender(job.id);
}

async function pollRender(id) {
  if (state.job !== id) return;
  let s;
  try {
    s = await (await fetch(`/render/${id}`)).json();
  } catch {
    return renderFailed('Lost the GNM server during the render.');
  }
  const frac = s.frames ? s.frame / s.frames : 0;
  if (s.state === 'identity') {
    $('render-fill').style.transform = `scaleX(${(0.08 * frac).toFixed(4)})`;
    $('render-detail').textContent = 'Reading the face across the whole clip';
  } else if (s.state === 'rendering') {
    $('render-fill').style.transform = `scaleX(${(0.08 + 0.9 * frac).toFixed(4)})`;
    const left = s.eta == null ? '' : `, about ${formatTime(s.eta)} left`;
    $('render-detail').textContent = `Frame ${s.frame} of ${s.frames}${left}`;
  } else if (s.state === 'encoding') {
    $('render-fill').style.transform = 'scaleX(0.99)';
    $('render-detail').textContent = 'Finishing the file';
  } else if (s.state === 'done') {
    return showResult(s.url);
  } else if (s.state === 'error') {
    return renderFailed(s.error || 'The render failed.');
  } else if (s.state === 'cancelled') {
    return;
  }
  setTimeout(() => pollRender(id), 500);
}

function formatTime(sec) {
  if (sec < 60) return `${sec} s`;
  return `${Math.floor(sec / 60)} min ${String(sec % 60).padStart(2, '0')} s`;
}

function renderFailed(message) {
  state.job = null;
  useSource('file');
  notice(message);
  setTimeout(() => notice(''), 6000);
}

function showResult(url) {
  state.job = null;
  body.dataset.source = 'result';
  $('render-panel').hidden = true;
  const video = $('result');
  video.src = `${url}?t=${Date.now()}`;
  video.hidden = false;
  video.muted = false;
  video.play().catch(() => {});
  $('download').href = url;
  $('download').download = `${(state.file?.name || 'video').replace(/\.[^.]+$/, '')}-gnm.mp4`;
}

function cancelRender() {
  if (state.job) fetch(`/render/${state.job}/cancel`, { method: 'POST' });
  state.job = null;
  useSource('file');
}

function toCamera() {
  if (state.cameraVideo) useSource('camera');
  else startCamera();
}

const grab = document.createElement('canvas');
const grabCtx = grab.getContext('2d', { alpha: false });

function pump(video) {
  const token = ++state.pumpToken;
  const send = async () => {
    if (token !== state.pumpToken) return;
    video.requestVideoFrameCallback(send);
    const ws = state.ws;
    // Two frames in flight hides the round trip; more would only queue.
    if (!ws || ws.readyState !== WebSocket.OPEN || state.encoding) return;
    if (state.nextId - 1 - state.lastAck >= 2 || ws.bufferedAmount > 512_000) return;
    if (!video.videoWidth) return;
    state.encoding = true;
    try {
      const id = state.nextId++;
      const bitmap = await createImageBitmap(video);
      const scale = Math.min(1, 960 / bitmap.width);
      const w = Math.round(bitmap.width * scale);
      const h = Math.round(bitmap.height * scale);
      if (grab.width !== w) { grab.width = w; grab.height = h; }
      grabCtx.drawImage(bitmap, 0, 0, w, h);
      const blob = await new Promise((r) => grab.toBlob(r, 'image/jpeg', 0.85));
      if (!blob || state.ws !== ws || ws.readyState !== WebSocket.OPEN) { bitmap.close(); return; }
      const jpeg = new Uint8Array(await blob.arrayBuffer());
      const msg = new Uint8Array(4 + jpeg.length);
      new DataView(msg.buffer).setUint32(0, id, true);
      msg.set(jpeg, 4);
      state.bitmaps.set(id, bitmap);
      ws.send(msg);
    } finally {
      state.encoding = false;
    }
  };
  video.requestVideoFrameCallback(send);
}

// ------------------------------------------------------------------ chrome

function status(text) {
  const s = $('status');
  if (s.textContent !== text) s.textContent = text;
}

function notice(text) {
  const n = $('notice');
  n.textContent = text;
  n.hidden = !text;
}

function setMode(mode) {
  comp.setMode(mode);
  body.dataset.mode = mode;
  for (const b of document.querySelectorAll('.modes button')) {
    b.setAttribute('aria-checked', String(b.dataset.mode === mode));
  }
}

function relearn() {
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify({ type: 'relearn' }));
}

for (const b of document.querySelectorAll('.modes button')) {
  b.addEventListener('click', () => setMode(b.dataset.mode));
}
$('relearn').addEventListener('click', relearn);
$('sweep').addEventListener('click', () => toggleSweep());
$('start').addEventListener('click', startCamera);
const fileInput = $('file');
for (const id of ['open-file', 'gate-file']) $(id).addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => { openFile(fileInput.files[0]); fileInput.value = ''; });
$('render').addEventListener('click', renderVideo);
$('render-cancel').addEventListener('click', cancelRender);
$('again').addEventListener('click', () => useSource('file'));
$('to-camera').addEventListener('click', toCamera);

// Drop a video anywhere on the page.
addEventListener('dragover', (e) => {
  if ([...e.dataTransfer.items].some((i) => i.kind === 'file')) {
    e.preventDefault();
    stageEl.classList.add('drop-target');
  }
});
addEventListener('dragleave', (e) => { if (!e.relatedTarget) stageEl.classList.remove('drop-target'); });
addEventListener('drop', (e) => {
  e.preventDefault();
  stageEl.classList.remove('drop-target');
  if (body.dataset.source === 'rendering') return;
  openFile(e.dataTransfer.files[0]);
});

addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (body.dataset.source === 'rendering' || body.dataset.source === 'result') return;
  const key = e.key.toLowerCase();
  const step = e.shiftKey ? 0.1 : 0.02;
  if (key === '1') setMode('plaster');
  else if (key === '2') setMode('wire');
  else if (key === '3') setMode('points');
  else if (key === 'h') body.classList.toggle('clean');
  else if (key === 'e') body.classList.toggle('show-readout');
  else if (key === 's') toggleSweep();
  else if (key === 'r') relearn();
  else if (key === 'd') state.debug = !state.debug;
  else if (key === 'arrowleft') { toggleSweep(false); setSplit(state.split - step); }
  else if (key === 'arrowright') { toggleSweep(false); setSplit(state.split + step); }
  else if (key === 'm') {
    state.mirror = !state.mirror;
    comp.setMirror(state.mirror);
    if (state.lastBitmap) drawFrame(state.lastBitmap);
  } else return;
  e.preventDefault();
});

// ------------------------------------------------------------------ readout loop

function tick() {
  if (body.classList.contains('show-readout')) readout.render();
  requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ boot

setSplit(0.5);
layoutStudio();

loadTopology()
  .then(() => {
    layoutStudio();
    studio.start();
    connect();
    requestAnimationFrame(tick);
  })
  .catch(() => {
    $('gate-error').textContent = 'The GNM server is not running. Start it with ./run.sh, then reload this page.';
  });
