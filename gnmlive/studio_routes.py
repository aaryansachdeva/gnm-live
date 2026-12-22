"""HTTP routes for GNM Body Studio (/studio and /api/body/*). The studio loads on first use."""

from __future__ import annotations

import asyncio
import json
import logging

import io

import cv2
import numpy as np
from aiohttp import web
from PIL import Image, ImageOps

try:  # iPhone photos (HEIC/HEIF)
  from pillow_heif import register_heif_opener
  register_heif_opener()
except ImportError:  # pragma: no cover
  pass


def decode_image(data: bytes, longest: int = 1280) -> np.ndarray | None:
  """Any photo (JPEG, PNG, WebP, iPhone HEIC) to an upright RGB array, longest side <= `longest`."""
  img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # honours EXIF rotation
  if img is not None:
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
  else:
    try:
      pil = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
      img = np.asarray(pil.convert("RGB"))
    except Exception:
      return None
  h, w = img.shape[:2]
  s = min(1.0, longest / max(h, w))
  if s < 1:
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
  return np.ascontiguousarray(img)

log = logging.getLogger("gnmlive.studio")
EXPORT_TYPES = {"glb": "model/gltf-binary", "fbx": "application/octet-stream", "obj": "text/plain"}


class StudioRoutes:

  def __init__(self, engine, pack, web_dir):
    self.engine = engine
    self.pack = pack
    self.web = web_dir
    self.studio = None
    self.loading = asyncio.Lock()
    from concurrent.futures import ThreadPoolExecutor
    from gnmlive.face_fit import FaceFitter
    self.fitter = FaceFitter()
    self.fit_pool = ThreadPoolExecutor(1, thread_name_prefix="face-fit")
    self.fit_job = 0          # bumps on every new face; a stale fit never lands
    self.fit_task = None

  async def get(self):
    async with self.loading:
      if self.studio is None:
        from gnmlive.studio import Studio
        loop = asyncio.get_running_loop()
        self.studio = await loop.run_in_executor(None, Studio, self.engine)
        log.info("body studio ready")
    return self.studio

  async def run(self, fn, *args):
    st = await self.get()

    def locked():
      with st.lock:
        return fn(*args)

    return await asyncio.get_running_loop().run_in_executor(None, locked)

  async def mesh_response(self, extra: dict | None = None):
    st = await self.get()
    verts, guides = await self.run(lambda: (lambda v: (v, st.guides(v)))(st.vertices()))
    return web.Response(body=self.pack({"type": "body", **st.state(), "guides": guides, **(extra or {})},
                                       {"vertices": verts}),
                        content_type="application/octet-stream")

  # ------------------------------------------------------------------ handlers
  async def page(self, _req):
    return web.FileResponse(self.web / "studio.html")

  async def topology(self, _req):
    st = await self.get()
    return web.Response(
        body=self.pack({"type": "body-topology", "specs": st.slider_specs(), "expressions": list(_expr_names()),
                        **st.state()}, st.topology()),
        content_type="application/octet-stream")

  async def mesh(self, _req):
    return await self.mesh_response()

  async def slider(self, req):
    body = await req.json()
    st = await self.get()
    await self.run(st.set_slider, body["key"], float(body["value"]))
    return await self.mesh_response()

  async def action(self, req):
    body = await req.json()
    st = await self.get()
    act, val = body.get("action"), body.get("value")
    if act in ("random_face", "reset", "clear_face"):
      self.fit_job += 1  # a face fit still running for older photos must not land on top

    def apply():
      if act == "random_body":
        st.randomize("body")
      elif act == "random_face":
        st.randomize("face")
      elif act == "reset":
        st.reset()
      elif act == "pose":
        st.pose = "T" if val == "T" else "A"
      elif act == "expression":
        st.expression = val if val in _expr_names() else "neutral"
      elif act == "strength":
        st.strength = float(np.clip(float(val), 0.0, 1.0))
      elif act == "clear_face":
        st.target_head = None
      else:
        raise web.HTTPBadRequest(text=f"unknown action {act}")

    await self.run(apply)
    return await self.mesh_response()

  async def face(self, req):
    reader = await req.multipart()
    images = []
    async for part in reader:
      if part.name == "photo":
        img = await asyncio.get_running_loop().run_in_executor(None, decode_image, await part.read(decode=False))
        if img is not None:
          images.append(img)
    if not images:
      return web.json_response({"error": "That photo could not be read. Use a JPEG, PNG or iPhone HEIC."}, status=400)
    st = await self.get()
    try:
      info = await self.run(st.match_face, images)  # quick preview, about a second
    except ValueError as exc:
      return web.json_response({"error": str(exc)}, status=422)
    # Then the accurate fit in the background; the page asks for it at /api/body/face/refined.
    self.fit_job += 1
    self.fit_task = asyncio.get_running_loop().run_in_executor(self.fit_pool, self.fitter.fit, images)
    return await self.mesh_response({"match": {**info, "refine": self.fit_job}})

  async def refined(self, req):
    job = int(req.query.get("job", "0"))
    if job != self.fit_job or self.fit_task is None:
      return web.json_response({"error": "superseded"}, status=409)
    try:
      ident = await asyncio.shield(self.fit_task)
    except ValueError as exc:
      return web.json_response({"error": str(exc)}, status=422)
    if job != self.fit_job:
      return web.json_response({"error": "superseded"}, status=409)
    st = await self.get()
    await self.run(st.set_face_identity, ident)
    return await self.mesh_response({"match": {"refined": True}})

  async def preview(self, req):
    """A browser-viewable JPEG of any photo, for formats Chrome cannot show (iPhone HEIC)."""
    data = await req.read()
    img = await asyncio.get_running_loop().run_in_executor(None, decode_image, data)
    if img is None:
      return web.json_response({"error": "That photo could not be read. Use a JPEG, PNG or iPhone HEIC."}, status=400)
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return web.Response(body=jpg.tobytes(), content_type="image/jpeg")

  async def export(self, req):
    q = req.query
    fmt = q.get("format", "glb")
    if fmt not in EXPORT_TYPES:
      return web.json_response({"error": "Format must be glb, fbx or obj."}, status=400)
    st = await self.get()
    try:
      data, name = await self.run(st.export, fmt, "T" if q.get("pose") == "T" else "A",
                                  "gnm" if q.get("names") == "gnm" else "mixamo", q.get("blendshapes", "1") == "1")
    except ValueError as exc:
      return web.json_response({"error": str(exc)}, status=422)
    except Exception as exc:  # noqa: BLE001  e.g. Blender failed during FBX conversion
      log.exception("export failed")
      return web.json_response({"error": f"Export failed: {exc}"}, status=500)
    stem = q.get("name") or "gnm-body"
    fname = f"{stem}.{fmt}"
    return web.Response(body=data, content_type=EXPORT_TYPES[fmt],
                        headers={"Content-Disposition": f'attachment; filename="{fname}"'})

  def register(self, router):
    router.add_get("/studio", self.page)
    router.add_get("/api/body/topology", self.topology)
    router.add_get("/api/body/mesh", self.mesh)
    router.add_post("/api/body/slider", self.slider)
    router.add_post("/api/body/action", self.action)
    router.add_post("/api/body/face", self.face)
    router.add_get("/api/body/face/refined", self.refined)
    router.add_post("/api/image/preview", self.preview)
    router.add_get("/api/body/export", self.export)


def _expr_names():
  from gnmlive.studio import EXPRESSIONS
  return EXPRESSIONS.keys()
