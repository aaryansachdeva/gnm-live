"""Replay a clip like the browser does (960 px JPEG frames, GMR every other frame) and save
overlays of GLR landmarks (white) and the posed mesh's landmark vertices (blue) for chosen frames."""
import os, sys
import cv2, numpy as np, mediapy as media
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnmlive.engine import Engine
src, out_dir = sys.argv[1], sys.argv[2]
picks = [int(x) for x in sys.argv[3].split(",")]
os.makedirs(out_dir, exist_ok=True)
frames = media.read_video(src)
e = Engine()
for i, f in enumerate(frames[: max(picks) + 1]):
  img = cv2.resize(np.ascontiguousarray(f[..., :3]), (960, 540), interpolation=cv2.INTER_AREA)
  ok, jpg = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
  img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)[..., ::-1].copy()
  tr = e.track(img)
  if tr.face and (e.params is None or i % 2 == 0):
    e.regress(img, tr)
  r = e.solve(tr)
  if i in picks:
    vis = img[..., ::-1].copy()
    if tr.face:
      for x, y in tr.coords.astype(int): cv2.circle(vis, (x, y), 1, (255, 255, 255), -1)
    if r.face:
      P = r.vertices[e.lmk_vertices]
      cam = (r.pose[:3, :3] @ P.T).T + r.pose[:3, 3]
      k = e.intrinsics(960, 540)
      uv = (k[:2, :2] @ (cam[:, :2] / cam[:, 2:3]).T).T + k[:2, 2]
      for j, (x, y) in enumerate(uv.astype(int)):
        cv2.circle(vis, (x, y), 2 if e.rigid_lmk[j] else 1, (255, 120, 40), -1)
    cv2.putText(vis, f"{i} fit {r.fit_px} held {r.held}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(f"{out_dir}/f{i:03d}.jpg", vis[100:540, 280:680])
print("done")
