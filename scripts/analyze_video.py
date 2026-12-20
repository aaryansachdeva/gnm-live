"""Diagnose live stability and overlay alignment on a sample video.

Reports per-frame raw GMR rotation behaviour (axis-angle magnitude, sign flips), frame-to-frame
jumps, and 2D reprojection error of the mesh's landmark vertices against GLR landmarks, before
and after a rigid PnP correction.
"""
import glob
import json
import os
import sys

import cv2
import mediapy as media
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnmlive.engine import Engine  # noqa: E402
from gnm.prediction.predictors.core import camera  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(f"{ROOT}/vendor/GNM/gnm/prediction/fitter/sample_data/video/set_01/*.mp4"))[0]
frames = media.read_video(path)
print("video", path, frames.shape)

e = Engine()
meta = json.load(open(os.path.expanduser("~/.cache/gnm/prediction/v4_0/landmarks/head/edge_xxs/metadata.json")))
lmk_idx = np.array(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"])
print("landmark vertex indices", lmk_idx.shape)

rows = []
prev = None
for i, frame in enumerate(frames[:120]):
  img = np.ascontiguousarray(frame[..., :3])
  h, w = img.shape[:2]
  if e.roi is None:
    boxes = e.detector.predict_from_image(img)
    e.roi = e.glr.roi_from_box(max(boxes, key=lambda b: b.confidence))
  p = e.glr.predict_from_image(img, roi=e.roi, refinement_steps=0)
  c = np.asarray(p.image_coordinates[0])
  s = np.asarray(p.normalized_sigmas[0]).mean(-1)
  e.roi = e.glr.roi_from_points(c, image_size=(w, h), clip_to_image=e.glr.crop_to_image)
  wts = 1.0 / np.maximum(s, 1e-4) ** 2
  groi = e.gmr.roi_from_points(c, weights=wts)
  k_full = camera.PinholeIntrinsics.from_image_sizes([(w, h)])
  g = e.gmr.predict_from_rois([img], [groi], camera_to_image=k_full.crop([groi]))
  rot = np.asarray(g.rotations[0])
  tr = np.asarray(g.translation[0])
  verts = np.asarray(e.shape(identity=g.identity[0], expression=g.expression[0], rotations=rot, translation=tr)).reshape(-1, 3)
  K = k_full.camera_to_image[0]
  P = verts[lmk_idx]
  proj = (K @ P.T).T
  proj = proj[:, :2] / proj[:, 2:3]
  err = np.linalg.norm(proj - c, axis=1)
  good = s < np.median(s) * 2
  # Rigid PnP correction.
  ok, rvec, tvec = cv2.solvePnP(P[good].astype(np.float64), c[good].astype(np.float64), K.astype(np.float64), None,
                                rvec=np.zeros(3), tvec=np.zeros(3), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
  proj2, _ = cv2.projectPoints(P.astype(np.float64), rvec, tvec, K.astype(np.float64), None)
  err2 = np.linalg.norm(proj2.reshape(-1, 2) - c, axis=1)
  rec = {
      "i": i,
      "rot_mag": np.linalg.norm(rot, axis=1).round(3).tolist(),
      "neck": rot[0].round(3).tolist(),
      "err_med": float(np.median(err[good])),
      "err_pnp": float(np.median(err2[good])),
      "pnp_r_deg": float(np.degrees(np.linalg.norm(rvec))),
      "pnp_t_mm": (tvec.ravel() * 1000).round(1).tolist(),
      "face_px": float(np.ptp(c[good, 0])),
  }
  if prev is not None:
    rec["d_rot"] = float(np.abs(rot - prev["rot"]).max())
    rec["d_expr"] = float(np.linalg.norm(np.asarray(g.expression[0]) - prev["expr"]))
    rec["d_vert_mm"] = float(np.abs(verts - tr - prev["verts"]).max() * 1000)
  prev = {"rot": rot, "expr": np.asarray(g.expression[0]), "verts": verts - tr}
  rows.append(rec)

for r in rows[::10]:
  print(json.dumps(r))
d_rot = np.array([r.get("d_rot", 0) for r in rows])
print("max d_rot", d_rot.max().round(3), "frames with d_rot>0.5:", int((d_rot > 0.5).sum()))
d_v = np.array([r.get("d_vert_mm", 0) for r in rows[1:]])
print("vertex jump mm: median", np.median(d_v).round(2), "p95", np.percentile(d_v, 95).round(2), "max", d_v.max().round(2))
d_e = np.array([r.get("d_expr", 0) for r in rows[1:]])
print("expr jump: median", np.median(d_e).round(3), "p95", np.percentile(d_e, 95).round(3), "max", d_e.max().round(3))
print("overlay err px (median per frame): raw", np.median([r["err_med"] for r in rows]).round(2),
      "after PnP", np.median([r["err_pnp"] for r in rows]).round(2),
      "face width px", np.median([r["face_px"] for r in rows]).round(0))
