// Start screen: the average GNM head turning slowly on the blue field.

import * as THREE from 'three';
import { buildHead, addStudioLights, makeRenderer } from './head.js';

const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

export class Studio {
  constructor(canvas) {
    this.renderer = makeRenderer(canvas);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(20, 1, 0.01, 10);
    this.pivot = new THREE.Group();
    this.scene.add(this.pivot);
    addStudioLights(this.scene);
    this.running = false;
    this.offset = { x: 0, y: 0, fill: 0.66 };
  }

  setTopology(topo) {
    this.head = buildHead(topo);
    const t = topo.template;
    let sx = 0, sy = 0, sz = 0;
    const n = t.length / 3;
    for (let i = 0; i < t.length; i += 3) { sx += t[i]; sy += t[i + 1]; sz += t[i + 2]; }
    this.head.group.position.set(-sx / n, -sy / n - 0.012, -sz / n);
    this.pivot.add(this.head.group);
  }

  layout(x, y, fill) {
    this.offset = { x, y, fill };
    const w = innerWidth, h = innerHeight;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.setViewOffset(w, h, -x * w, -y * h, w, h);
    this.camera.updateProjectionMatrix();
    const visibleAt1 = 2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2);
    const byHeight = 0.36 / (fill * visibleAt1);
    const byWidth = 0.3 / (0.8 * visibleAt1 * (w / h));
    this.camera.position.set(0, 0, Math.max(byHeight, byWidth));
  }

  start() {
    this.running = true;
    const tick = (now) => {
      if (!this.running) return;
      this.pivot.rotation.y = REDUCED ? 0.3 : Math.sin(now / 2400) * 0.42;
      this.renderer.render(this.scene, this.camera);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  stop() { this.running = false; }
}
