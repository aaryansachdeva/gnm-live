"""Run the live engine over a clip (GMR on alternate frames, like the async thread) and
report overlay fit, visible jitter and timings."""
import glob, os, sys, time
import mediapy as media, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnmlive.engine import Engine
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(f"{ROOT}/vendor/GNM/gnm/prediction/fitter/sample_data/video/set_01/*.mp4"))[0]
frames = media.read_video(path)
e = Engine()
proj_hist, fits, t_fast, t_slow, held, raw_hist = [], [], [], [], 0, []
for i, f in enumerate(frames):
  img = np.ascontiguousarray(f[..., :3])
  t0 = time.perf_counter()
  tr = e.track(img)
  raw_hist.append(tr.coords if tr.face else None)
  if tr.face and (e.params is None or i % 2 == 0):
    t_slow.append(e.regress(img, tr))
  r = e.solve(tr)
  t_fast.append((time.perf_counter() - t0) * 1000 - (t_slow[-1] if (tr.face and i % 2 == 0) else 0))
  if not r.face:
    proj_hist.append(None); continue
  held += r.held
  fits.append(r.fit_px)
  P = r.vertices[e.lmk_vertices]
  cam = (r.pose[:3, :3] @ P.T).T + r.pose[:3, 3]
  k = e.intrinsics(r.width, r.height)
  uv = (k[:2, :2] @ (cam[:, :2] / cam[:, 2:3]).T).T + k[:2, 2]
  proj_hist.append(uv)
acc = [np.linalg.norm(proj_hist[i+1] - 2*proj_hist[i] + proj_hist[i-1], axis=1).mean()
       for i in range(1, len(proj_hist)-1) if all(p is not None for p in proj_hist[i-1:i+2])]
print(f"frames {len(frames)} held {held} | fit px median {np.median(fits):.2f} p95 {np.percentile(fits,95):.2f}")
print(f"overlay jitter (2nd diff px) median {np.median(acc):.2f} p95 {np.percentile(acc,95):.2f} max {np.max(acc):.2f}")
print(f"fast path ms median {np.median(t_fast[5:]):.1f} | GMR ms median {np.median(t_slow[3:]):.1f}")
raw = [np.linalg.norm(raw_hist[i+1] - 2*raw_hist[i] + raw_hist[i-1], axis=1).mean()
       for i in range(1, len(raw_hist)-1) if all(p is not None for p in raw_hist[i-1:i+2])]
print(f"raw landmark 2nd diff px median {np.median(raw):.2f} p95 {np.percentile(raw,95):.2f}  (motion + noise baseline)")
