"""Per-frame diagnostics for a clip at render processing size: fit, held, depth, head size."""
import os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnmlive.engine import Engine
from gnmlive.render import probe, _decoder, PROCESS_MAX_SIDE
import pathlib
src = pathlib.Path(sys.argv[1]); out = sys.argv[2]
p = probe(src)
s = min(1.0, PROCESS_MAX_SIDE / max(p.width, p.height))
pw, ph = int(round(p.width * s / 2)) * 2, int(round(p.height * s / 2)) * 2
e = Engine()
for i, f in enumerate(_decoder(src, p, (pw, ph))):
  img = np.ascontiguousarray(f)
  tr = e.track(img, now=i / p.fps)
  if tr.face: e.regress(img, tr)
  r = e.solve(tr)
  if i % 30 == 0:
    line = f"frame {i:3d} face {tr.face} res {r.face} held {r.held} fit {r.fit_px}"
    if r.face:
      P = r.vertices[e.lmk_vertices]
      cam = (r.pose[:3, :3] @ P.T).T + r.pose[:3, 3]
      k = e.intrinsics(pw, ph)
      uv = (k[:2, :2] @ (cam[:, :2] / cam[:, 2:3]).T).T + k[:2, 2]
      line += f" z {r.pose[2,3]:.3f} proj_w {np.ptp(uv[:,0]):.0f} lmk_w {np.ptp(tr.coords[tr.mask,0]):.0f} id_norm {np.linalg.norm(e.params.identity):.2f}"
      vis = img[..., ::-1].copy()
      for x, y in tr.coords.astype(int): cv2.circle(vis, (x, y), 2, (255, 255, 255), -1)
      for x, y in uv.astype(int): cv2.circle(vis, (x, y), 2, (255, 120, 40), -1)
      cv2.imwrite(f"{out}_{i:03d}.jpg", vis)
    print(line, flush=True)
