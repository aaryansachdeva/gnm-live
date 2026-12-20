// The GNM head as three.js objects: plaster mesh, wireframe, point cloud, and a
// depth-only occluder so wire and points hide the far side of the head.

import * as THREE from 'three';

// Region ids from the server: 0 skin, 1 sclera, 2 iris, 3 pupil, 4 teeth, 5 mouth.
const REGION_COLORS = ['#f2ede3', '#ebe6dc', '#3557d6', '#0b1446', '#f4efe2', '#6e4c55'];
const CHALK = new THREE.Color('#f4efe6');

export function buildHead(topo, { fade = false } = {}) {
  const { triangles, edges, region, template } = topo;
  const count = template.length / 3;
  const alphaAt = (i) => (fade ? topo.fade[i] : 1);

  const positions = new Float32Array(template);
  const position = new THREE.BufferAttribute(positions, 3);
  position.setUsage(THREE.DynamicDrawUsage);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', position);
  geometry.setIndex(new THREE.BufferAttribute(triangles, 1));
  const colors = new Float32Array(count * 4);
  const palette = REGION_COLORS.map((c) => new THREE.Color(c));
  for (let i = 0; i < count; i++) {
    const c = palette[region[i]];
    colors.set([c.r, c.g, c.b, alphaAt(i)], i * 4);
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 4));
  geometry.computeVertexNormals();

  const plaster = new THREE.Mesh(
    geometry,
    new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.84, metalness: 0, transparent: fade }),
  );
  const occluder = new THREE.Mesh(
    geometry,
    new THREE.MeshBasicMaterial({ colorWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }),
  );
  occluder.renderOrder = -1;

  const chalk = (alpha) => {
    const a = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) a.set([CHALK.r, CHALK.g, CHALK.b, alpha * alphaAt(i)], i * 4);
    return new THREE.BufferAttribute(a, 4);
  };

  const lineGeometry = new THREE.BufferGeometry();
  lineGeometry.setAttribute('position', position);
  lineGeometry.setAttribute('color', chalk(0.62));
  lineGeometry.setIndex(new THREE.BufferAttribute(edges, 1));
  const wire = new THREE.LineSegments(lineGeometry, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true }));

  const pointGeometry = new THREE.BufferGeometry();
  pointGeometry.setAttribute('position', position);
  pointGeometry.setAttribute('color', chalk(0.9));
  const points = new THREE.Points(
    pointGeometry,
    new THREE.PointsMaterial({ vertexColors: true, size: 2.1, sizeAttenuation: false, transparent: true }),
  );

  for (const o of [plaster, occluder, wire, points]) o.frustumCulled = false;
  const group = new THREE.Group();
  group.add(plaster, occluder, wire, points);

  let mode = 'plaster';
  const head = {
    group,
    positions,
    setMode(m) {
      mode = m;
      plaster.visible = m === 'plaster';
      occluder.visible = m !== 'plaster';
      wire.visible = m === 'wire';
      points.visible = m === 'points';
    },
    setVertices(v) {
      positions.set(v);
      position.needsUpdate = true;
      if (mode === 'plaster') geometry.computeVertexNormals();
    },
    touch() {
      position.needsUpdate = true;
      if (mode === 'plaster') geometry.computeVertexNormals();
    },
  };
  head.setMode('plaster');
  return head;
}

// Plaster in a studio: warm key, cool rim, Klein-blue bounce from below.
export function addStudioLights(scene) {
  scene.add(new THREE.HemisphereLight('#f6f1e8', '#1736a8', 1.15));
  const key = new THREE.DirectionalLight('#fff3e2', 2.6);
  key.position.set(-0.7, 0.9, 1.0);
  const rim = new THREE.DirectionalLight('#a9bcff', 2.2);
  rim.position.set(0.9, 0.35, -0.9);
  const fill = new THREE.DirectionalLight('#dfe6ff', 0.5);
  fill.position.set(0.8, -0.2, 0.8);
  scene.add(key, rim, fill);
}

export function makeRenderer(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  return renderer;
}
