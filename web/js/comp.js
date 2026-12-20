// The B side: the GNM head rendered with a camera that matches the model's intrinsics
// and the video's cover crop, so it lands on your face in the very frame it came from.

import * as THREE from 'three';
import { buildHead, makeRenderer } from './head.js';

// OpenCV camera (x right, y down, z forward) -> three camera (y up, looking down -z).
const CV_TO_GL = new THREE.Matrix4().makeScale(1, -1, -1);
const MIRROR = new THREE.Matrix4().makeScale(-1, 1, 1);

export class Comp {
  constructor(canvas) {
    this.renderer = makeRenderer(canvas);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.02, 10);
    this.root = new THREE.Group();
    this.root.matrixAutoUpdate = false;
    this.scene.add(this.root);

    // Light from the camera's side so the cast reads as sitting in your room.
    this.scene.add(new THREE.HemisphereLight('#f6f1e8', '#56618e', 1.1));
    const key = new THREE.DirectionalLight('#fff2e0', 2.4);
    key.position.set(-0.5, 0.6, 0.6);
    const rim = new THREE.DirectionalLight('#d2daf7', 1.4);
    rim.position.set(0.8, 0.3, -1.6);
    this.scene.add(key, rim);

    this.mirror = true;
    this.mode = 'plaster';
    this.visible = false;
    this.pose = new THREE.Matrix4();
    this.size = { w: 1, h: 1, srcW: 16, srcH: 9, fy: 10 };
    this.fit = 'cover'; // 'contain' for video files, so the preview matches the render
  }

  setTopology(topo) {
    this.head = buildHead(topo, { fade: true });
    this.root.add(this.head.group);
    this.head.setMode(this.mode);
  }

  setMode(mode) {
    this.mode = mode;
    this.head?.setMode(mode);
    this.head?.touch();
    this.render();
  }

  setMirror(on) { this.mirror = on; this._applyPose(); this.render(); }

  setFit(fit) { this.fit = fit; this._applyCamera(); this.render(); }

  // Stage size in CSS px; source image size and focal length in source pixels.
  resize(w, h) {
    this.size.w = w;
    this.size.h = h;
    this.renderer.setSize(w, h, false);
    this._applyCamera();
    this.render();
  }

  update(header, blobs) {
    if (!this.head) return;
    const { width, height, intrinsics } = header;
    if (header.face && blobs.vertices) {
      const fy = intrinsics[1];
      if (width !== this.size.srcW || height !== this.size.srcH || fy !== this.size.fy) {
        Object.assign(this.size, { srcW: width, srcH: height, fy });
        this._applyCamera();
      }
      this.head.setVertices(blobs.vertices);
      // Server pose is row-major; Matrix4.set takes row-major arguments.
      this.pose.set(...blobs.pose);
      this._applyPose();
      this.visible = true;
    } else {
      this.visible = false;
    }
    this.root.visible = this.visible;
    this.render();
  }

  _applyPose() {
    const m = new THREE.Matrix4();
    if (this.mirror) m.multiply(MIRROR);
    m.multiply(CV_TO_GL).multiply(this.pose);
    this.root.matrix.copy(m);
    this.root.matrixWorldNeedsUpdate = true;
  }

  _applyCamera() {
    const { w, h, srcW, srcH, fy } = this.size;
    const scale = this.fit === 'contain' ? Math.min(w / srcW, h / srcH) : Math.max(w / srcW, h / srcH);
    const fullW = srcW * scale;
    const fullH = srcH * scale;
    this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(srcH / 2 / fy));
    this.camera.aspect = srcW / srcH;
    this.camera.setViewOffset(fullW, fullH, (fullW - w) / 2, (fullH - h) / 2, w, h);
    this.camera.updateProjectionMatrix();
  }

  render() { this.renderer.render(this.scene, this.camera); }
}
