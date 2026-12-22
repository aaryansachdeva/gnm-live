"""GNM Body Studio: your face on Google's GNM Body, body controls in real measurements, and
exports for Blender, Unity and Unreal.

Face: photos -> GNM Head identity (GNM Prediction) -> neutral head mesh. The body's own face
parameters are small residuals (most head shape rides on the body build), so instead of fitting
them, the matched head is placed on the body's head through an exact vertex map
(gnmlive/bodymap.py): rigidly aligned on the face each time the body changes, faded out down the
neck. The face stays yours whatever the body sliders do.

Body: sliders in centimetres. Each moves the skeleton-PCA and body-build parameters along the
direction that changes that one measurement, learned by regression over sampled bodies (cached).
"""

from __future__ import annotations

import io
import json
import math
import pathlib
import shutil
import subprocess
import tempfile
import threading

import numpy as np
from scipy.spatial import ConvexHull

from gnm.shape import gnm_numpy, gnm_utils
from gnmlive.bodymap import head_to_body

V4 = gnm_numpy.GNMMajorVersion.V4
CACHE = pathlib.Path.home() / ".cache" / "gnmlive" / "studio_sliders_v2.npz"

SLIDERS = [  # key, label
    ("height", "Height"),
    ("shoulders", "Shoulder width"),
    ("chest", "Chest"),
    ("waist", "Waist"),
    ("hips", "Hips"),
    ("legs", "Leg length"),
    ("arms", "Arm length"),
    ("torso", "Torso length"),
]

EXPRESSIONS = {  # OpenXR blendshape weights for the preview chips
    "neutral": {},
    "smile": {"lip_corner_puller_l": 1, "lip_corner_puller_r": 1, "cheek_raiser_l": 0.6, "cheek_raiser_r": 0.6},
    "surprise": {"jaw_drop": 0.6, "upper_lid_raiser_l": 1, "upper_lid_raiser_r": 1,
                 "inner_brow_raiser_l": 1, "inner_brow_raiser_r": 1, "outer_brow_raiser_l": 1, "outer_brow_raiser_r": 1},
    "wink": {"eyes_closed_l": 1, "cheek_raiser_l": 0.5, "lip_corner_puller_l": 0.5},
    "frown": {"brow_lowerer_l": 1, "brow_lowerer_r": 1, "lip_corner_depressor_l": 0.8, "lip_corner_depressor_r": 0.8},
}

MIXAMO = {"hips": "Hips", "spine_1": "Spine", "spine_2": "Spine1", "spine_3": "Spine2", "neck": "Neck",
          "head": "Head", "left_eye": "LeftEye", "right_eye": "RightEye"}
for side, S in (("left", "Left"), ("right", "Right")):
  MIXAMO.update({f"{side}_shoulder": f"{S}Shoulder", f"{side}_arm": f"{S}Arm", f"{side}_elbow": f"{S}ForeArm",
                 f"{side}_hand": f"{S}Hand", f"{side}_leg": f"{S}UpLeg", f"{side}_knee": f"{S}Leg",
                 f"{side}_foot": f"{S}Foot", f"{side}_toe_base": f"{S}ToeBase"})
  for finger in ("thumb", "index", "middle", "ring", "pinky"):
    for k in range(1, 5):
      MIXAMO[f"{side}_hand_{finger}_{k}"] = f"{S}Hand{finger.capitalize()}{k}"


def _smoothstep(x):
  x = np.clip(x, 0.0, 1.0)
  return x * x * (3 - 2 * x)


def _rigid(src: np.ndarray, dst: np.ndarray):
  """Rotation + translation taking src onto dst (Kabsch); returns a function on points."""
  ms, md = src.mean(0), dst.mean(0)
  u, _, vt = np.linalg.svd((src - ms).T @ (dst - md))
  d = np.eye(3)
  d[2, 2] = np.sign(np.linalg.det(u @ vt))
  r = (u @ d @ vt).T
  return lambda x: (x - ms) @ r.T + md


class Studio:

  def __init__(self, engine):
    self.engine = engine  # GNM Head + GNM Prediction models (shared with the live view)
    self.lock = threading.Lock()
    self.body = gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.BODY)
    self.head = engine.shape
    xr = gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    self.map = head_to_body(self.head, self.body)
    self.xr_names = list(xr.expression_names)
    self.xr_basis = np.asarray(xr.expression_basis, np.float32)  # (68, 17821, 3) on GNM Head order
    idx = gnm_utils.region_to_component_indices_map(gnm_utils.BasisType.IDENTITY, self.body)
    self.idx = {k: np.asarray(v) for k, v in idx.items()}
    self.skel_pca = np.asarray(self.body.skeletal_pca_mapping, np.float32)
    self.names = list(self.body.joint_names)
    self.parents = [int(p) for p in self.body.joint_parent_indices]
    # Face blend: matched head fully above the chin, fading out over the upper neck.
    ht = np.asarray(self.head.template_vertex_positions)
    face = self.head.vertex_group_mask("hockey_mask")
    skin = self.head.vertex_group_mask("skin")
    chin = np.percentile(ht[face, 1], 2)
    w = _smoothstep((ht[:, 1] - (chin - 0.07)) / 0.06)
    w[~skin] = 1.0
    self.face_w = w[:, None].astype(np.float32)
    self.face_mask = face
    self._calibrate()
    self.reset()

  # ------------------------------------------------------------------ state
  def reset(self) -> None:
    self.z = np.zeros(self.skel_pca.shape[0], np.float32)
    self.b = np.zeros(len(self.idx["body"]), np.float32)
    self.f = np.zeros(len(self.idx["face"]), np.float32)
    self.h = np.zeros(len(self.idx["hand"]), np.float32)
    self.target_head = None  # matched head (17821, 3), GNM Head order
    self.strength = 1.0
    self.pose = "A"
    self.expression = "neutral"

  def identity(self) -> np.ndarray:
    ident = np.zeros(self.body.identity_dim, np.float32)
    ident[self.idx["skel"]] = self.z @ self.skel_pca
    ident[self.idx["body"]] = self.b
    ident[self.idx["face"]] = self.f
    ident[self.idx["hand"]] = self.h
    return ident

  def randomize(self, what: str, seed: int | None = None) -> None:
    rng = np.random.default_rng(seed)
    if what in ("body", "all"):
      self.z = rng.standard_normal(self.z.shape).astype(np.float32) * 0.8
      self.b = rng.standard_normal(self.b.shape).astype(np.float32) * 0.8
      self.h = rng.standard_normal(self.h.shape).astype(np.float32) * 0.6
    if what in ("face", "all"):
      self.f = rng.standard_normal(self.f.shape).astype(np.float32)
      self.target_head = None

  # ------------------------------------------------------------------ geometry
  def _rotations(self, ident: np.ndarray) -> np.ndarray:
    rot = np.zeros((self.body.num_joints, 3), np.float32)
    if self.pose != "T":
      return rot
    joints = np.asarray(self.body.joint_positions_bind_pose(identity=ident))
    for side, sign in (("left", 1.0), ("right", -1.0)):
      a, e = joints[self.names.index(f"{side}_arm")], joints[self.names.index(f"{side}_elbow")]
      d = (e - a) / np.linalg.norm(e - a)
      t = np.array([sign, 0.0, 0.0])
      axis = np.cross(d, t)
      ang = math.atan2(np.linalg.norm(axis), float(np.dot(d, t)))
      rot[self.names.index(f"{side}_arm")] = axis / (np.linalg.norm(axis) + 1e-9) * ang
    return np.asarray(self.body.world_aligned_to_bone_aligned_rotations(rot), np.float32)

  def _expression_delta(self) -> np.ndarray | None:
    weights = EXPRESSIONS.get(self.expression) or {}
    if not weights:
      return None
    d = np.zeros(self.xr_basis.shape[1:], np.float32)
    for name, wgt in weights.items():
      d += wgt * self.xr_basis[self.xr_names.index(name)]
    return d

  def vertices(self, pose: str | None = None, expression: bool = True) -> np.ndarray:
    """Posed mesh (A- or T-pose) with the matched face and the preview expression."""
    ident = self.identity()
    prev = self.pose
    if pose:
      self.pose = pose
    rot = self._rotations(ident)
    self.pose = prev if pose else self.pose
    v = np.asarray(self.body(identity=ident, rotations=rot), np.float32).reshape(-1, 3).copy()
    hv = v[self.map]
    if self.target_head is not None and self.strength > 0:
      aligned = _rigid(self.target_head[self.face_mask], hv[self.face_mask])(self.target_head)
      w = self.face_w * self.strength
      hv = hv * (1 - w) + aligned * w
    if expression:
      d = self._expression_delta()
      if d is not None:
        hv = hv + d
    v[self.map] = hv
    return v

  def joints(self, pose: str) -> np.ndarray:
    ident = self.identity()
    prev, self.pose = self.pose, pose
    rot = self._rotations(ident)
    self.pose = prev
    tr = np.asarray(self.body.get_posed_joint_transforms(identity=ident, rotations=rot,
                                                         translation=np.zeros(3, np.float32)))
    return tr[:, :3, 3].astype(np.float32)

  def guides(self, v: np.ndarray) -> dict:
    """Where each slider's measurement sits on the shown body, so the viewer can draw the tape.

    Lengths are bone lines through the body; girths are rings taken on the T-pose trunk (the
    trunk does not move between A and T, the arms do).
    """
    J = {n: p for n, p in zip(self.names, self.joints(self.pose))}
    skin = v[self.skin_idx]
    floor, top = float(skin[:, 1].min()), float(skin[:, 1].max())
    tv = v if self.pose == "T" else self.vertices(pose="T", expression=False)
    TJ = J if self.pose == "T" else {n: p for n, p in zip(self.names, self.joints("T"))}
    x = -float(np.abs(skin[skin[:, 1] < 0.6, 0]).max()) - 0.18
    r = lambda a: np.round(np.asarray(a, np.float64), 4).tolist()
    up = np.array([0, 0.05, 0])
    g = {
        "height": {"lines": [[[x, floor, 0], [x, top, 0]], [[x - 0.04, top, 0], [x + 0.04, top, 0]],
                             [[x - 0.04, floor, 0], [x + 0.04, floor, 0]]], "anchor": [x, 0.5 * (floor + top), 0]},
        "shoulders": {"lines": [r([J["left_arm"], J["right_arm"]])], "anchor": r(J["left_arm"] + up)},
        "arms": {"lines": [r([J["left_arm"], J["left_elbow"], J["left_hand"]])], "anchor": r(J["left_elbow"])},
        "legs": {"lines": [r([J["left_leg"], J["left_knee"], J["left_foot"],
                              [J["left_foot"][0], floor, J["left_foot"][2]]])], "anchor": r(J["left_knee"])},
        "torso": {"lines": [r([J["hips"], J["spine_1"], J["spine_2"], J["spine_3"], J["neck"]])],
                  "anchor": r(J["spine_2"])},
    }
    for key, y in (("chest", TJ["spine_3"][1] + 0.4 * (TJ["neck"][1] - TJ["spine_3"][1])),
                   ("waist", 0.5 * (TJ["spine_1"][1] + TJ["spine_2"][1])),
                   ("hips", TJ["hips"][1] - 0.05)):
      band = tv[self.trunk[np.abs(tv[self.trunk, 1] - y) < 0.01]]
      if len(band) < 10:
        continue
      hull = band[ConvexHull(band[:, [0, 2]]).vertices]
      ring = np.column_stack([hull[:, 0] * 1.015, np.full(len(hull), y), hull[:, 2] * 1.015])
      g[key] = {"rings": [r(ring)], "anchor": r(ring[np.argmax(ring[:, 0])])}
    return g

  # ------------------------------------------------------------------ measurements
  def _measure(self, v: np.ndarray, joints: np.ndarray) -> dict[str, float]:
    J = {n: joints[i] for i, n in enumerate(self.names)}
    skin = v[self.skin_idx]
    m = {
        "height": float(skin[:, 1].max() - skin[:, 1].min()),
        "shoulders": float(np.linalg.norm(J["left_arm"] - J["right_arm"])),
        "legs": float(0.5 * (J["left_leg"][1] + J["right_leg"][1]) - skin[:, 1].min()),
        "arms": float(0.5 * (np.linalg.norm(J["left_arm"] - J["left_elbow"]) + np.linalg.norm(J["left_elbow"] - J["left_hand"])
                             + np.linalg.norm(J["right_arm"] - J["right_elbow"]) + np.linalg.norm(J["right_elbow"] - J["right_hand"]))),
        "torso": float(J["neck"][1] - J["hips"][1]),
    }
    # Girths like a tailor takes them: on the T-pose body (arms out of the way), at chest,
    # natural-waist and seat height. A 2D convex hull's "area" is its perimeter (a tape measure).
    for key, y in (("chest", J["spine_3"][1] + 0.4 * (J["neck"][1] - J["spine_3"][1])),
                   ("waist", 0.5 * (J["spine_1"][1] + J["spine_2"][1])),
                   ("hips", J["hips"][1] - 0.05)):
      band = self.trunk[np.abs(v[self.trunk, 1] - y) < 0.01]
      pts = v[band][:, [0, 2]]
      m[key] = float(ConvexHull(pts).area) if len(pts) > 10 else 0.0
    return m

  def _calibrate(self) -> None:
    skin = self.body.vertex_group_mask("skin")
    self.skin_idx = np.nonzero(skin)[0]
    arms = np.zeros(self.body.num_vertices, bool)
    for n in self.body.vertex_group_names:
      if any(k in n for k in ("forearm", "hand", "upper_arm", "_arm")):
        arms |= self.body.vertex_group_mask(n)
    self.trunk = np.nonzero(skin & ~arms)[0]
    if CACHE.exists():
      d = np.load(CACHE)
      self.m0, self.coef, self.lo, self.hi = d["m0"], d["coef"], d["lo"], d["hi"]
      return
    rng = np.random.default_rng(7)
    n_z, n_b = self.skel_pca.shape[0], len(self.idx["body"])
    X, Y = [], []
    for _ in range(320):
      z = rng.standard_normal(n_z).astype(np.float32)
      b = rng.standard_normal(n_b).astype(np.float32)
      ident = np.zeros(self.body.identity_dim, np.float32)
      ident[self.idx["skel"]] = z @ self.skel_pca
      ident[self.idx["body"]] = b
      self.pose = "T"
      v = np.asarray(self.body(identity=ident, rotations=self._rotations(ident)), np.float32).reshape(-1, 3)
      self.pose = "A"
      j = np.asarray(self.body.joint_positions_bind_pose(identity=ident), np.float32)
      m = self._measure(v, j)
      X.append(np.concatenate([z, b]))
      Y.append([m[k] for k, _ in SLIDERS])
    X, Y = np.asarray(X), np.asarray(Y)
    A = np.hstack([np.ones((len(X), 1)), X])
    sol, *_ = np.linalg.lstsq(A, Y, rcond=None)
    self.m0, self.coef = sol[0], sol[1:].T  # coef: (sliders, n_z + n_b)
    self.lo, self.hi = np.percentile(Y, 1, axis=0), np.percentile(Y, 99, axis=0)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, m0=self.m0, coef=self.coef, lo=self.lo, hi=self.hi)

  def slider_values(self) -> dict[str, float]:
    p = np.concatenate([self.z, self.b])
    pred = self.m0 + self.coef @ p
    return {k: round(float(pred[i]) * 100, 1) for i, (k, _) in enumerate(SLIDERS)}  # cm

  def slider_specs(self) -> list[dict]:
    return [{"key": k, "label": lab, "min": round(float(self.lo[i]) * 100 - 2, 0), "max": round(float(self.hi[i]) * 100 + 2, 0)}
            for i, (k, lab) in enumerate(SLIDERS)]

  def set_slider(self, key: str, cm: float) -> None:
    i = [k for k, _ in SLIDERS].index(key)
    p = np.concatenate([self.z, self.b]).astype(np.float64)
    cur = self.m0[i] + self.coef[i] @ p
    d = self.coef[i]
    p += (cm / 100.0 - cur) * d / float(d @ d)
    p = np.clip(p, -3.5, 3.5)  # stay inside the model's plausible range
    n = len(self.z)
    self.z, self.b = p[:n].astype(np.float32), p[n:].astype(np.float32)

  # ------------------------------------------------------------------ face
  def match_face(self, images: list[np.ndarray]) -> dict:
    """Photos -> averaged GNM Head identity -> neutral head that the body will wear."""
    eng = self.engine.fork()
    total, weight, used = None, 0.0, 0
    for img in images:
      got = eng.identity_sample(np.ascontiguousarray(img))
      if got is None:
        continue
      ident, conf = got
      total = conf * ident if total is None else total + conf * ident
      weight += conf
      used += 1
    if total is None:
      raise ValueError("No face found. Use a clear, front-facing photo with good light.")
    self.set_face_identity((total / weight).astype(np.float32))
    return {"photos": len(images), "used": used}

  def set_face_identity(self, ident: np.ndarray) -> None:
    """Wear this GNM Head identity (from the quick preview or the full fit)."""
    # Transfer only what the identity changes (your head minus the average GNM Head), on top of
    # the body's own average head. Both averages are identical on the face, so the face is exactly
    # the fitted one, while the neck stays the body's neck instead of GNM Head's differently shaped
    # neck (up to 4 cm apart), which is what used to leave a ledge under the jaw.
    if not hasattr(self, "_head_base"):
      h0 = np.asarray(self.head(identity=np.zeros(self.head.identity_dim, np.float32)), np.float32).reshape(-1, 3)
      b0 = np.asarray(self.body(identity=np.zeros(self.body.identity_dim, np.float32)), np.float32).reshape(-1, 3)[self.map]
      self._head_base = (h0, _rigid(b0[self.face_mask], h0[self.face_mask])(b0))
    h0, b0 = self._head_base
    hi = np.asarray(self.head(identity=np.asarray(ident, np.float32)), np.float32).reshape(-1, 3)
    self.target_head = (hi - h0 + b0).astype(np.float32)

  # ------------------------------------------------------------------ export
  def export(self, fmt: str, pose: str, names: str, blendshapes: bool) -> tuple[bytes, str]:
    v = self.vertices(pose=pose, expression=False)
    if fmt == "obj":
      return self._obj(v), "gnm-body.obj"
    glb = self._glb(v, self.joints(pose), names, blendshapes)
    if fmt == "glb":
      return glb, "gnm-body.glb"
    if fmt == "fbx":
      return self._fbx(glb), "gnm-body.fbx"
    raise ValueError(f"Unknown format {fmt}")

  def _obj(self, v: np.ndarray) -> bytes:
    out = io.StringIO()
    out.write("# GNM Body (Google, Apache 2.0), made with GNM Live\n")
    for p in v:
      out.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
    for q in np.asarray(self.body.quads):
      out.write("f " + " ".join(str(int(i) + 1) for i in q) + "\n")
    return out.getvalue().encode()

  def _glb(self, v: np.ndarray, joints: np.ndarray, names: str, blendshapes: bool) -> bytes:
    import pygltflib as G
    tris = np.asarray(self.body.triangles, np.uint32)
    nrm = np.zeros_like(v)
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
      np.add.at(nrm, tris[:, k], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    w = np.asarray(self.body.skinning_weights, np.float32).T  # (V, 64)
    top = np.argsort(-w, axis=1)[:, :4]
    tw = np.take_along_axis(w, top, axis=1)
    tw /= np.maximum(tw.sum(1, keepdims=True), 1e-9)
    blobs, views, accessors = bytearray(), [], []

    def add(arr: np.ndarray, target=None, gtype=None, ctype=None, minmax=False):
      arr = np.ascontiguousarray(arr)
      while len(blobs) % 4:
        blobs.append(0)
      views.append(G.BufferView(buffer=0, byteOffset=len(blobs), byteLength=arr.nbytes, target=target))
      blobs.extend(arr.tobytes())
      acc = G.Accessor(bufferView=len(views) - 1, componentType=ctype, count=len(arr), type=gtype)
      if minmax:
        acc.min = arr.min(0).tolist()
        acc.max = arr.max(0).tolist()
      accessors.append(acc)
      return len(accessors) - 1

    F, U8, U32 = G.FLOAT, G.UNSIGNED_BYTE, G.UNSIGNED_INT
    pos = add(v.astype(np.float32), G.ARRAY_BUFFER, G.VEC3, F, True)
    nor = add(nrm.astype(np.float32), G.ARRAY_BUFFER, G.VEC3, F)
    jnt = add(top.astype(np.uint8), G.ARRAY_BUFFER, G.VEC4, U8)
    wgt = add(tw.astype(np.float32), G.ARRAY_BUFFER, G.VEC4, F)
    ind = add(tris.reshape(-1), G.ELEMENT_ARRAY_BUFFER, G.SCALAR, U32)
    attrs = G.Attributes(POSITION=pos, NORMAL=nor, JOINTS_0=jnt, WEIGHTS_0=wgt)
    targets, target_names = [], []
    if blendshapes:  # Google's 68 OpenXR face shapes, moved onto the body's head (sparse)
      for k, name in enumerate(self.xr_names):
        d = self.xr_basis[k]
        moving = np.nonzero(np.linalg.norm(d, axis=1) > 1e-7)[0]
        if not len(moving):
          continue
        dense = np.zeros_like(v)
        dense[self.map[moving]] = d[moving]
        targets.append({"POSITION": add(dense.astype(np.float32), G.ARRAY_BUFFER, G.VEC3, F, True)})
        target_names.append(name)
    prim = G.Primitive(attributes=attrs, indices=ind, material=0, targets=targets or None)
    mesh = G.Mesh(name="GNMBody", primitives=[prim], weights=[0.0] * len(targets) if targets else None,
                  extras={"targetNames": target_names} if targets else None)
    label = (lambda n: "mixamorig:" + MIXAMO.get(n, n)) if names == "mixamo" else (lambda n: n)
    nodes = []
    for i, n in enumerate(self.names):
      p = self.parents[i]
      local = joints[i] - (joints[p] if p >= 0 else 0)
      nodes.append(G.Node(name=label(n), translation=[float(x) for x in local], children=[]))
    for i, p in enumerate(self.parents):
      if p >= 0:
        nodes[p].children.append(i)
    ibm = np.tile(np.eye(4, dtype=np.float32), (len(joints), 1, 1))
    ibm[:, :3, 3] = -joints
    ibm_acc = add(ibm.transpose(0, 2, 1).reshape(len(joints), 16), None, G.MAT4, F)
    mesh_node = len(nodes)
    nodes.append(G.Node(name="GNMBody", mesh=0, skin=0))
    root = len(nodes)
    nodes.append(G.Node(name="GNMBodyRig", children=[self.parents.index(-1), mesh_node]))
    skin = G.Skin(joints=list(range(len(self.names))), inverseBindMatrices=ibm_acc, skeleton=self.parents.index(-1))
    material = G.Material(name="Skin", doubleSided=False, pbrMetallicRoughness=G.PbrMetallicRoughness(
        baseColorFactor=[0.83, 0.68, 0.58, 1.0], metallicFactor=0.0, roughnessFactor=0.6))
    gltf = G.GLTF2(asset=G.Asset(generator="GNM Live body studio", copyright="GNM Body by Google (Apache 2.0)"),
                   scene=0, scenes=[G.Scene(nodes=[root])], nodes=nodes, meshes=[mesh], skins=[skin],
                   materials=[material], accessors=accessors, bufferViews=views,
                   buffers=[G.Buffer(byteLength=len(blobs))])
    gltf.set_binary_blob(bytes(blobs))
    return b"".join(gltf.save_to_bytes())

  def _fbx(self, glb: bytes) -> bytes:
    blender = shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
    if not pathlib.Path(blender).exists():
      raise ValueError("FBX needs Blender (free, blender.org). Install it, or export GLB: Unity and Unreal import GLB too.")
    with tempfile.TemporaryDirectory() as tmp:
      src, dst = pathlib.Path(tmp) / "in.glb", pathlib.Path(tmp) / "out.fbx"
      src.write_bytes(glb)
      script = pathlib.Path(tmp) / "convert.py"
      script.write_text(
          "import bpy, sys\n"
          "a = sys.argv[sys.argv.index('--') + 1:]\n"
          "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
          "bpy.ops.import_scene.gltf(filepath=a[0])\n"
          "bpy.ops.export_scene.fbx(filepath=a[1], add_leaf_bones=False, bake_anim=False,"
          " use_armature_deform_only=True, mesh_smooth_type='FACE')\n")
      subprocess.run([blender, "-b", "--factory-startup", "-P", str(script), "--", str(src), str(dst)],
                     check=True, capture_output=True, timeout=180)
      return dst.read_bytes()

  # ------------------------------------------------------------------ wire format
  def topology(self) -> dict:
    tris = np.asarray(self.body.triangles, np.uint32)
    region = np.zeros(self.body.num_vertices, np.uint8)  # 0 skin, 1 sclera, 2 iris, 3 pupil, 4 teeth, 5 mouth
    for name, rid in (("scleras", 1), ("irises", 2), ("pupils", 3), ("teeth", 4), ("gums", 5), ("tongue", 5),
                      ("mouth_sock", 5)):
      if name in self.body.vertex_group_names:
        region[self.body.vertex_group_mask(name)] = rid
    # GNM's real polygons (quads), as unique edges, for the Polygons and Wire looks.
    q = np.asarray(self.body.quads, np.int64)
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0).astype(np.uint32)
    return {"triangles": tris, "region": region, "edges": e.reshape(-1)}

  def state(self) -> dict:
    return {"sliders": self.slider_values(), "face": self.target_head is not None, "strength": self.strength,
            "pose": self.pose, "expression": self.expression}
