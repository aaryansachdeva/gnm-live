"""Fit of the raw PnP pose vs the filtered pose that is actually sent, per frame."""
import os, sys
import cv2, numpy as np, mediapy as media
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnmlive.engine import Engine
frames = media.read_video(sys.argv[1])
e = Engine()
rows = []
for i, f in enumerate(frames[:240]):
  img = cv2.resize(np.ascontiguousarray(f[..., :3]), (960, 540), interpolation=cv2.INTER_AREA)
  tr = e.track(img)
  if tr.face and (e.params is None or i % 2 == 0):
    e.regress(img, tr)
  r = e.solve(tr)
  if not r.face or r.held:
    continue
  P = r.vertices[e.lmk_vertices]
  cam = (r.pose[:3, :3] @ P.T).T + r.pose[:3, 3]
  k = e.intrinsics(960, 540)
  uv = (k[:2, :2] @ (cam[:, :2] / cam[:, 2:3]).T).T + k[:2, 2]
  shown = float(np.median(np.linalg.norm(uv - tr.coords, axis=1)[e.rigid_lmk & tr.mask]))
  rows.append((i, r.fit_px, shown, float(e.tvec[2, 0]), float(r.pose[2, 3])))
a = np.array(rows)
print("raw fit median", np.median(a[:, 1]).round(2), "| shown (filtered) fit median", np.median(a[:, 2]).round(2), "p95", np.percentile(a[:, 2], 95).round(2), "max", a[:, 2].max().round(2))
for r in rows[::20]:
  print(f"frame {r[0]:3d} raw {r[1]:5.2f}px shown {r[2]:6.2f}px  z raw {r[3]:.3f} z shown {r[4]:.3f}")
