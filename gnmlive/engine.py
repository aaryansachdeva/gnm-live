"""Live GNM Head prediction, split into a fast path and a slow path.

Fast path, every camera frame (`track` then `solve`, ~8 ms):
  1. GLR dense landmarks inside a tracked ROI (re-detect when the track drops).
  2. The head mesh in its own frame (neck rotation zeroed) from the latest smoothed
     expression / identity / head + eye rotations.
  3. Rigid PnP of that mesh's 729 landmark vertices onto the GLR landmarks gives the
     camera-from-head pose, so the overlay lands on the face to ~2-3 px.
  4. Pose smoothed as a quaternion with sign continuity (axis-angle near 180 degrees flips
     sign between frames; filtering it directly made the head collapse).

Slow path, whenever its thread is free (`regress`, ~37 ms): GMR regresses identity,
expression and joint rotations from a crop built on smoothed landmarks. Identity is
learned over the first frames, then locked.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import threading
import time

import cv2
import numpy as np

from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr as gmr_lib
from gnm.prediction.predictors import landmarks as glr_lib
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion

from gnmlive.filters import OneEuro, QuatOneEuro

log = logging.getLogger("gnmlive.engine")

V4 = gnm_numpy.GNMMajorVersion.V4
HEAD = gnm_numpy.GNMVariant.HEAD

IDENTITY_FRAMES = 40  # good GMR frames averaged before the identity locks
LOST_SIGMA = 0.06  # median ROI-normalized sigma above which the track is lost
BAD_FIT = 0.06  # PnP median residual, as a fraction of face width, that marks a bad frame


@dataclasses.dataclass
class Track:
  face: bool
  width: int
  height: int
  coords: np.ndarray | None = None  # (729, 2) raw
  smooth: np.ndarray | None = None  # (729, 2) filtered
  nsig: np.ndarray | None = None  # (729,)
  mask: np.ndarray | None = None  # (729,) in frame
  ms: float = 0.0
  stamp: float | None = None  # frame time the filters used


@dataclasses.dataclass
class FrameResult:
  face: bool
  width: int
  height: int
  vertices: np.ndarray | None = None  # (V, 3) head frame, metres
  landmarks: np.ndarray | None = None  # (729, 2) source px, for the debug overlay
  pose: np.ndarray | None = None  # (4, 4) OpenCV camera-from-head
  intrinsics: tuple[float, float, float, float] | None = None  # fx, fy, cx, cy
  openxr: np.ndarray | None = None
  identity_progress: float = 0.0
  fit_px: float = 0.0
  held: bool = False
  timings: dict[str, float] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Params:
  identity: np.ndarray
  expression: np.ndarray
  joints: np.ndarray  # (3, 3) head, left eye, right eye axis-angle
  stamp: float


class Engine:
  """Models plus per-session tracking state. `track`/`solve` run on one thread,
  `regress` on another; they share `self.params` under `self.lock`."""

  def __init__(self, landmark_preset: str = "edge_xxs", accelerator: str = "gpu"):
    t0 = time.perf_counter()
    preset = catalog.LandmarkModelPreset[landmark_preset.upper()]
    self.glr = glr_lib.LandmarkModel.from_remote(V4, HEAD, preset=preset, accelerator=accelerator)
    self.gmr = gmr_lib.GMRModel.from_remote(
        V4, HEAD, preset=catalog.GMRModelPreset.VIT_LARGE,
        signature="inference_with_camera_to_image", accelerator=accelerator,
    )
    self.detector = iterative_detector.IterativeDetector(model=self.glr)
    self.shape = gnm_numpy.GNM.from_remote(version=V4, variant=HEAD)
    self.openxr = openxr_conversion.OpenXRConversion.from_remote(V4)
    self.openxr_names = list(
        gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD).expression_names
    )
    self.landmark_preset = landmark_preset
    self.lmk_vertices = self._landmark_vertex_indices(landmark_preset)
    # Pose is fitted on landmarks over bone only (nose, forehead, temples, cheekbones,
    # under-eyes, ears), so a lagging or wrong expression can never drag the head around.
    rigid_regions = ("nose_region", "forehead_region", "left_temple_region", "right_temple_region",
                     "left_zygomatic_region", "right_zygomatic_region", "left_infraorbital_region",
                     "right_infraorbital_region", "ears")
    rigid = np.any([self.shape.vertex_group_mask(r) for r in rigid_regions], axis=0)
    self.rigid_lmk = rigid[self.lmk_vertices]
    self.lock = threading.Lock()
    # A TFLite interpreter is not re-entrant; the live session and render jobs share these.
    self.glr_lock = threading.Lock()
    self.gmr_lock = threading.Lock()
    log.info("models ready in %.1fs (%s, %s)", time.perf_counter() - t0, landmark_preset, accelerator)
    self.reset()

  _MODEL_ATTRS = ("glr", "gmr", "detector", "shape", "openxr", "openxr_names", "landmark_preset",
                  "lmk_vertices", "rigid_lmk", "glr_lock", "gmr_lock")

  def fork(self) -> "Engine":
    """A new session (its own tracking, filters, identity) sharing this one's models."""
    other = object.__new__(Engine)
    for name in self._MODEL_ATTRS:
      setattr(other, name, getattr(self, name))
    other.lock = threading.Lock()
    other.reset()
    return other

  def lock_identity(self, identity: np.ndarray) -> None:
    """Use a known identity from the first frame (offline renders estimate it up front)."""
    with self.lock:
      self.identity = np.asarray(identity, np.float32)
      self.id_frames = IDENTITY_FRAMES

  @staticmethod
  def _landmark_vertex_indices(preset: str) -> np.ndarray:
    """GLR landmark i sits on GNM vertex lmk[i] (from the checkpoint metadata)."""
    import os
    path = os.path.expanduser(f"~/.cache/gnm/prediction/v4_0/landmarks/head/{preset}/metadata.json")
    meta = json.load(open(path))
    for sig in meta["signatures"]:
      for task in sig["tasks"]:
        if "landmarks" in task and "landmark_indices" in task["landmarks"]:
          return np.asarray(task["landmarks"]["landmark_indices"], np.int64)
    raise RuntimeError("landmark vertex indices missing from GLR metadata")

  # ------------------------------------------------------------------ state
  def reset(self) -> None:
    """Forget the face: re-detect, re-learn identity, drop the pose."""
    with self.lock:
      self.roi = None
      self.params: Params | None = None
      self.relearn()
      self.f_lmk = OneEuro(min_cutoff=3.0, beta=0.05)
      self.f_expr = OneEuro(min_cutoff=2.2, beta=0.08)
      self.f_joints = OneEuro(min_cutoff=2.5, beta=0.5)
      self.f_rot = QuatOneEuro(min_cutoff=3.0, beta=1.5)
      self.f_depth = OneEuro(min_cutoff=1.5, beta=3.0)
      self.rvec = None
      self.tvec = None
      self.last: FrameResult | None = None
      self.bad_run = 0

  def relearn(self) -> None:
    self.id_sum = np.zeros(self.shape.identity_dim, np.float64)
    self.id_weight = 0.0
    self.id_frames = 0
    self.identity = np.zeros(self.shape.identity_dim, np.float32)

  @property
  def identity_progress(self) -> float:
    return min(1.0, self.id_frames / IDENTITY_FRAMES)

  @staticmethod
  def intrinsics(w: int, h: int) -> np.ndarray:
    return camera.PinholeIntrinsics.from_image_sizes([(w, h)]).camera_to_image[0].astype(np.float64)

  # ------------------------------------------------------------------ fast path
  def track(self, image: np.ndarray, now: float | None = None) -> Track:
    """`now` is the frame time in seconds (video time offline; wall clock when omitted)."""
    t0 = time.perf_counter()
    now = t0 if now is None else now
    h, w = image.shape[:2]
    fresh = self.roi is None
    if fresh:
      with self.glr_lock:
        boxes = [b for b in self.detector.predict_from_image(image) if b is not None]
      if not boxes:
        return Track(False, w, h, ms=_ms(t0))
      self.roi = self.glr.roi_from_box(max(boxes, key=lambda b: b.confidence))
    with self.glr_lock:
      pred = self.glr.predict_from_image(image, roi=self.roi, refinement_steps=1 if fresh else 0)
    coords = np.asarray(pred.image_coordinates[0], np.float32)
    nsig = np.asarray(pred.normalized_sigmas[0], np.float32)
    nsig = nsig.mean(axis=-1) if nsig.ndim == 2 else nsig
    mask = (
        np.all(np.isfinite(coords), axis=-1)
        & (coords[:, 0] >= 0) & (coords[:, 0] <= w)
        & (coords[:, 1] >= 0) & (coords[:, 1] <= h)
    )
    median_sigma = float(np.median(nsig[mask])) if mask.any() else math.inf
    if mask.sum() < 200 or not median_sigma < LOST_SIGMA:
      self.roi = None
      return Track(False, w, h, ms=_ms(t0))
    smooth = self.f_lmk(coords, now)
    # Track the ROI on smoothed points: a jittery crop makes jittery predictions.
    try:
      self.roi = self.glr.roi_from_points(smooth, image_size=(w, h), clip_to_image=self.glr.crop_to_image)
    except ValueError:
      self.roi = None
    return Track(True, w, h, coords, smooth, nsig, mask, _ms(t0), now)

  def solve(self, tr: Track) -> FrameResult:
    """Mesh in head frame from the latest params, then PnP pose onto this frame."""
    t = {"landmarks": tr.ms}
    with self.lock:
      params = self.params
    if not tr.face or params is None:
      self.rvec = self.tvec = None
      return FrameResult(False, tr.width, tr.height, identity_progress=self.identity_progress, timings=t)

    now = tr.stamp if tr.stamp is not None else time.perf_counter()
    t0 = time.perf_counter()
    expression = self.f_expr(params.expression, now)
    joints = self.f_joints(params.joints, now)
    rotations = np.concatenate([np.zeros((1, 3), np.float32), joints], axis=0)
    vertices = np.asarray(
        self.shape(identity=params.identity, expression=expression, rotations=rotations,
                   translation=np.zeros(3, np.float32)),
        np.float32,
    ).reshape(-1, 3)
    t["shape"] = _ms(t0)

    t0 = time.perf_counter()
    k = self.intrinsics(tr.width, tr.height)
    pts3 = vertices[self.lmk_vertices].astype(np.float64)
    pts2 = tr.coords.astype(np.float64)
    sel = tr.mask & self.rigid_lmk & (tr.nsig < 1.5 * np.median(tr.nsig[tr.mask]))
    ok, rvec, tvec, resid = self._pnp(pts3, pts2, sel, k)
    if ok:
      # Second pass without the worst 15% (occlusion, hair over the brow).
      keep = sel.copy()
      cut = np.percentile(resid[sel], 85)
      keep[sel] = resid[sel] <= cut
      ok2, rvec2, tvec2, resid2 = self._pnp(pts3, pts2, keep, k, rvec, tvec)
      if ok2:
        rvec, tvec, resid = rvec2, tvec2, resid2
    face_w = float(np.ptp(pts2[sel, 0])) if sel.any() else 1.0
    fit = float(np.median(resid[sel])) if ok else math.inf
    t["pose"] = _ms(t0)

    if not ok or fit > BAD_FIT * face_w:
      # Hold the last good frame rather than show a collapsed fit.
      self.bad_run += 1
      if self.bad_run > 6:
        self.roi = None
        self.rvec = self.tvec = None
      if self.last is not None and self.bad_run <= 6:
        return dataclasses.replace(self.last, held=True, timings=t)
      return FrameResult(False, tr.width, tr.height, identity_progress=self.identity_progress, timings=t)
    self.bad_run = 0
    self.rvec, self.tvec = rvec, tvec

    # Smooth rotation and depth (they barely move the image), then solve x/y so the rigid
    # landmarks' centroid projects exactly where the raw fit puts it: no lag, no swimming.
    rmat = cv2.Rodrigues(rvec)[0]
    r_f = _quat_to_mat(self.f_rot(_mat_to_quat(rmat), now)).astype(np.float64)
    centroid = pts3[sel].mean(axis=0)
    raw_cam = rmat @ centroid + tvec.ravel()
    t_z = float(self.f_depth(np.array([tvec[2, 0]]), now)[0])
    rc = r_f @ centroid
    z = rc[2] + t_z
    t_x = raw_cam[0] / raw_cam[2] * z - rc[0]
    t_y = raw_cam[1] / raw_cam[2] * z - rc[1]
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = r_f
    pose[:3, 3] = (t_x, t_y, t_z)

    t0 = time.perf_counter()
    xr = np.asarray(self.openxr.pca_to_openxr(expression), np.float32).reshape(-1)
    t["openxr"] = _ms(t0)

    result = FrameResult(
        True, tr.width, tr.height,
        vertices=vertices, pose=pose, landmarks=tr.coords,
        intrinsics=(float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])),
        openxr=xr, identity_progress=self.identity_progress, fit_px=round(fit, 2), timings=t,
    )
    self.last = result
    return result

  def _pnp(self, pts3, pts2, sel, k, rvec=None, tvec=None):
    if sel.sum() < 30:
      return False, None, None, None
    if rvec is None and self.rvec is not None:
      rvec, tvec = self.rvec.copy(), self.tvec.copy()
    if rvec is None:
      ok, rvec, tvec = cv2.solvePnP(pts3[sel], pts2[sel], k, None, flags=cv2.SOLVEPNP_SQPNP)
    else:
      ok, rvec, tvec = cv2.solvePnP(pts3[sel], pts2[sel], k, None, rvec=rvec.copy(), tvec=tvec.copy(),
                                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2, 0] <= 0.05:
      return False, None, None, None
    proj, _ = cv2.projectPoints(pts3, rvec, tvec, k, None)
    resid = np.linalg.norm(proj.reshape(-1, 2) - pts2, axis=1)
    return True, rvec, tvec, resid

  # ------------------------------------------------------------------ slow path
  def regress(self, image: np.ndarray, tr: Track) -> float:
    """GMR on a crop around the smoothed landmarks; updates `self.params`."""
    t0 = time.perf_counter()
    h, w = image.shape[:2]
    weights = np.where(tr.mask, 1.0 / np.maximum(tr.nsig, 1e-4) ** 2, 0.0).astype(np.float32)
    try:
      groi = self.gmr.roi_from_points(tr.smooth, weights=weights, mask=tr.mask)
    except ValueError:
      return _ms(t0)
    k = camera.PinholeIntrinsics.from_image_sizes([(w, h)]).crop([groi])
    with self.gmr_lock:
      g = self.gmr.predict_from_rois([image], [groi], camera_to_image=k)
    identity = np.asarray(g.identity[0], np.float32)
    with self.lock:
      if self.id_frames < IDENTITY_FRAMES:
        conf = 1.0 / max(float(np.median(tr.nsig[tr.mask])), 1e-3)
        self.id_sum += conf * identity
        self.id_weight += conf
        self.id_frames += 1
        mean = (self.id_sum / self.id_weight).astype(np.float32)
        p = self.identity_progress
        # Ease from the average head toward yours so the morph reads on camera.
        self.identity = mean * (1.0 - (1.0 - p) ** 3)
      self.params = Params(
          identity=self.identity.copy(),
          expression=np.asarray(g.expression[0], np.float32),
          joints=np.asarray(g.rotations[0][1:], np.float32),
          stamp=time.perf_counter(),
      )
    return _ms(t0)

  def identity_sample(self, image: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Identity and a confidence from one standalone frame (fresh detection)."""
    self.roi = None
    tr = self.track(image)
    if not tr.face:
      return None
    weights = np.where(tr.mask, 1.0 / np.maximum(tr.nsig, 1e-4) ** 2, 0.0).astype(np.float32)
    try:
      groi = self.gmr.roi_from_points(tr.coords, weights=weights, mask=tr.mask)
    except ValueError:
      return None
    h, w = image.shape[:2]
    k = camera.PinholeIntrinsics.from_image_sizes([(w, h)]).crop([groi])
    with self.gmr_lock:
      g = self.gmr.predict_from_rois([image], [groi], camera_to_image=k)
    conf = 1.0 / max(float(np.median(tr.nsig[tr.mask])), 1e-3)
    from gnmlive.face_fit import cap_identity  # Google's GMR identity cap; GMR alone can overshoot
    return cap_identity(np.asarray(g.identity[0], np.float32)), conf

  # --------------------------------------------------------------- topology
  def topology(self) -> dict[str, np.ndarray]:
    """Static mesh data the browser needs once."""
    s = self.shape
    cornea = s.vertex_group_mask("eye_exteriors")  # opaque here; it would hide the irises
    tris = np.asarray(s.triangles, np.int64)
    tris = tris[~cornea[tris].all(axis=1)].astype(np.uint32)
    quads = np.asarray(s.quads, np.int64)
    quads = quads[~cornea[quads].all(axis=1)]
    edges = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0).astype(np.uint32)
    # Region per vertex: 0 skin, 1 sclera, 2 iris, 3 pupil, 4 teeth, 5 mouth.
    region = np.zeros(s.num_vertices, np.uint8)
    for name, rid in (("scleras", 1), ("irises", 2), ("pupils", 3),
                      ("teeth", 4), ("gums", 5), ("tongue", 5), ("mouth_sock", 5)):
      region[s.vertex_group_mask(name)] = rid
    template = np.asarray(s.template_vertex_positions, np.float32)
    # Neck fade for the comp: cut along a plane through the chin and the earlobes (in the
    # side view, z forward / y up), so the cast ends at the jawline instead of a collar.
    chin = template[s.vertex_group_mask("chin_region")]
    ears = template[s.vertex_group_mask("ears")]
    c = chin[np.argmin(chin[:, 1])]
    e = ears[np.argmin(ears[:, 1])]
    slope = (e[1] - c[1]) / (e[2] - c[2])
    cut = np.minimum(c[1] + (template[:, 2] - c[2]) * slope, e[1])  # level off behind the ears
    fade = np.clip((template[:, 1] - (cut - 0.03)) / 0.025, 0.0, 1.0).astype(np.float32)
    return {"triangles": tris, "edges": edges, "region": region, "template": template, "fade": fade}


def _ms(t0: float) -> float:
  return round((time.perf_counter() - t0) * 1000, 1)


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
  w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
  x = math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
  y = math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
  z = math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
  x = math.copysign(x, m[2, 1] - m[1, 2])
  y = math.copysign(y, m[0, 2] - m[2, 0])
  z = math.copysign(z, m[1, 0] - m[0, 1])
  q = np.array([w, x, y, z], np.float64)
  return q / np.linalg.norm(q)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
  w, x, y, z = q
  return np.array([
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ], np.float32)
