// Start screen, right half: the average GNM Body, in plaster, turning slowly beside the live head.

import * as THREE from 'three';
import { unpack } from './protocol.js';
import { addStudioLights, makeRenderer } from './head.js';

const canvas = document.getElementById('body-preview');
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const REGION_COLORS = ['#f2ede3', '#ebe6dc', '#3557d6', '#0b1446', '#f4efe2', '#6e4c55'];

async function get(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(path);
  return unpack(await res.arrayBuffer());
}

async function boot() {
  const [topo, mesh] = [await get('/api/body/topology'), await get('/api/body/mesh')];
  const renderer = makeRenderer(canvas);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(22, 1, 0.05, 50);
  addStudioLights(scene);

  const count = topo.blobs.region.length;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(mesh.blobs.vertices, 3));
  geometry.setIndex(new THREE.BufferAttribute(topo.blobs.triangles, 1));
  const colors = new Float32Array(count * 3);
  const palette = REGION_COLORS.map((c) => new THREE.Color(c));
  for (let i = 0; i < count; i++) palette[topo.blobs.region[i]].toArray(colors, i * 3);
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  const box = geometry.boundingBox;
  const height = box.max.y - box.min.y;
  const pivot = new THREE.Group();
  const body = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, metalness: 0 }));
  body.position.y = -(box.min.y + height / 2);
  pivot.add(body);
  scene.add(pivot);

  function layout() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // The body stands in the upper part of the half, clear of the text below it.
    const fill = 0.46;
    const dist = height / (fill * 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    camera.position.set(0, 0, dist);
    camera.setViewOffset(w, h, 0, h * 0.17, w, h);
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(layout).observe(canvas);
  layout();
  canvas.classList.add('ready');

  const tick = (now) => {
    if (document.body.dataset.phase !== 'gate') return;  // the live view has taken over
    pivot.rotation.y = REDUCED ? -0.3 : Math.sin(now / 2400 + 1.2) * 0.42;
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

if (getComputedStyle(canvas).display !== 'none') boot().catch(() => {});
