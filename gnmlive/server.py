"""HTTP + WebSocket server for GNM Live.

GET /            the page (web/)
GET /topology    static mesh data (binary pack)
WS  /ws          client sends u32 frame id + JPEG (binary) or JSON commands (text);
                 server answers each processed frame with one binary pack echoing the id.

Two threads per session: the fast loop (landmarks + PnP + mesh, every frame) and the slow
loop (GMR regression, whenever it is free, on the newest tracked frame).

Binary pack: u32 header length | UTF-8 JSON header | pad to 4 | float32/u8 blobs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pathlib
import signal
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from gnmlive.engine import Engine, FrameResult
from gnmlive.render import RenderJob, Settings, new_job_dir
from gnmlive.studio_routes import StudioRoutes

log = logging.getLogger("gnmlive")
ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
RENDERS = ROOT / "renders"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


def pack(meta: dict, blobs: dict[str, np.ndarray]) -> bytes:
  entries, chunks, offset = [], [], 0
  for name, arr in blobs.items():
    raw = np.ascontiguousarray(arr).tobytes()
    entries.append({"name": name, "dtype": str(arr.dtype), "shape": list(arr.shape), "offset": offset})
    pad = (-len(raw)) % 4
    chunks.append(raw + b"\0" * pad)
    offset += len(raw) + pad
  header = json.dumps({**meta, "blobs": entries}).encode()
  header += b" " * ((-(4 + len(header))) % 4)
  return struct.pack("<I", len(header)) + header + b"".join(chunks)


def result_pack(r: FrameResult, frame_id: int, fps: float, gmr_fps: float) -> bytes:
  meta = {
      "type": "frame",
      "id": frame_id,
      "face": r.face,
      "held": r.held,
      "width": r.width,
      "height": r.height,
      "intrinsics": r.intrinsics,
      "identityProgress": round(r.identity_progress, 3),
      "fitPx": r.fit_px,
      "timings": r.timings,
      "fps": round(fps, 1),
      "gmrFps": round(gmr_fps, 1),
  }
  blobs = {}
  if r.face:
    blobs = {
        "vertices": r.vertices.astype(np.float32),
        "landmarks": r.landmarks.astype(np.float32),
        "pose": r.pose.astype(np.float32),
        "openxr": r.openxr.astype(np.float32),
    }
  return pack(meta, blobs)


class Rate:
  def __init__(self):
    self.stamps: list[float] = []

  def tick(self) -> None:
    now = time.perf_counter()
    self.stamps.append(now)
    while self.stamps and now - self.stamps[0] > 1.0:
      self.stamps.pop(0)

  @property
  def value(self) -> float:
    return float(len(self.stamps))


class App:

  def __init__(self, engine: Engine):
    self.engine = engine
    self.fast = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fast")
    self.slow = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slow")
    self.raw_topology = engine.topology()
    self.topology = pack(
        {"type": "topology", "openxrNames": engine.openxr_names, "landmarkPreset": engine.landmark_preset},
        self.raw_topology,
    )
    self.jobs: dict[str, RenderJob] = {}
    RENDERS.mkdir(exist_ok=True)

  # ------------------------------------------------------------------ offline renders
  async def render_start(self, req):
    busy = [j for j in self.jobs.values() if j.state in ("queued", "identity", "rendering", "encoding")]
    if busy:
      return web.json_response({"error": "A render is already running. Wait for it or cancel it."}, status=409)
    reader = await req.multipart()
    fields: dict[str, str] = {}
    out_dir = new_job_dir(RENDERS)
    src = None
    async for part in reader:
      if part.name == "video":
        ext = pathlib.Path(part.filename or "input.mp4").suffix.lower()
        src = out_dir / f"input{ext if ext in VIDEO_EXTS else '.mp4'}"
        with open(src, "wb") as f:
          while chunk := await part.read_chunk(1 << 20):
            f.write(chunk)
      else:
        fields[part.name] = (await part.text()).strip()
    if src is None or src.stat().st_size == 0:
      return web.json_response({"error": "No video arrived. Choose the file again."}, status=400)
    settings = Settings(
        split=min(1.0, max(0.0, float(fields.get("split", 0.5)))),
        mode=fields.get("mode", "plaster") if fields.get("mode") in ("plaster", "wire", "points") else "plaster",
        sweep=fields.get("sweep") == "1",
        line=fields.get("line", "1") == "1",
    )
    job = RenderJob(self.engine, self.raw_topology, src, out_dir, settings)
    self.jobs[job.id] = job
    job.start()
    log.info("render %s started: %s %s", job.id, src.name, settings)
    return web.json_response(job.status())

  async def render_status(self, req):
    job = self.jobs.get(req.match_info["id"])
    if job is None:
      return web.json_response({"error": "No such render."}, status=404)
    return web.json_response(job.status())

  async def render_cancel(self, req):
    job = self.jobs.get(req.match_info["id"])
    if job is not None:
      job.cancelled = True
    return web.json_response({"ok": True})

  async def index(self, _req):
    return web.FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})

  async def topo(self, _req):
    return web.Response(body=self.topology, content_type="application/octet-stream")

  async def ws(self, req):
    sock = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024, compress=False)
    await sock.prepare(req)
    # One engine, one face: a new page takes over and the old one is told why it stopped.
    previous = getattr(self, "active", None)
    self.active = sock
    if previous is not None and not previous.closed:
      await previous.close(code=4000, message=b"Opened in another tab")
    log.info("client connected")
    loop = asyncio.get_running_loop()
    engine = self.engine
    await loop.run_in_executor(self.fast, engine.reset)
    latest: list[bytes | None] = [None]
    wake = asyncio.Event()
    fps, gmr_fps = Rate(), Rate()
    slow_busy = [False]

    def decode(msg: bytes):
      frame_id = struct.unpack_from("<I", msg, 0)[0]
      img = cv2.imdecode(np.frombuffer(msg, np.uint8, offset=4), cv2.IMREAD_COLOR)
      return frame_id, (None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    def run_slow(img, tr):
      try:
        engine.regress(img, tr)
        gmr_fps.tick()
      except Exception:  # noqa: BLE001
        log.exception("regress failed")
      finally:
        slow_busy[0] = False

    def fast_step(msg: bytes):
      frame_id, img = decode(msg)
      if img is None:
        return None
      tr = engine.track(img)
      if tr.face and not slow_busy[0]:
        slow_busy[0] = True
        if engine.params is None:
          run_slow(img, tr)  # first frame: wait for parameters inline
        else:
          self.slow.submit(run_slow, img, tr)
      return frame_id, engine.solve(tr)

    async def worker():
      while not sock.closed:
        await wake.wait()
        wake.clear()
        msg, latest[0] = latest[0], None
        if msg is None:
          continue
        try:
          out = await loop.run_in_executor(self.fast, fast_step, msg)
        except Exception:  # noqa: BLE001  keep the session alive on a bad frame
          log.exception("frame failed")
          engine.roi = None
          continue
        if out is None:
          continue
        fps.tick()
        if sock.closed:
          break
        try:
          await sock.send_bytes(result_pack(out[1], out[0], fps.value, gmr_fps.value))
        except (ConnectionResetError, RuntimeError):
          break

    task = asyncio.create_task(worker())
    try:
      async for msg in sock:
        if msg.type == WSMsgType.BINARY:
          latest[0] = msg.data  # newest frame wins; stale ones are dropped
          wake.set()
        elif msg.type == WSMsgType.TEXT:
          cmd = json.loads(msg.data)
          if cmd.get("type") == "relearn":
            await loop.run_in_executor(self.fast, engine.relearn)
          elif cmd.get("type") == "reset":
            await loop.run_in_executor(self.fast, engine.reset)
    finally:
      task.cancel()
      log.info("client disconnected")
    return sock


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--port", type=int, default=8765)
  ap.add_argument("--landmarks", default="edge_xxs", choices=["edge_xxs", "vit_large"])
  ap.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu"])
  args = ap.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
  engine = Engine(args.landmarks, args.accelerator)
  app = App(engine)
  @web.middleware
  async def no_cache(request, handler):
    resp = await handler(request)
    resp.headers["Cache-Control"] = "no-store"
    return resp

  web_app = web.Application(middlewares=[no_cache], client_max_size=8 * 1024**3)
  web_app.router.add_get("/", app.index)
  web_app.router.add_get("/topology", app.topo)
  web_app.router.add_get("/ws", app.ws)
  web_app.router.add_post("/render", app.render_start)
  web_app.router.add_get("/render/{id}", app.render_status)
  web_app.router.add_post("/render/{id}/cancel", app.render_cancel)
  web_app.router.add_static("/renders/", RENDERS)
  StudioRoutes(engine, pack, WEB).register(web_app.router)
  web_app.router.add_static("/", WEB)
  print(f"GNM Live ready: http://localhost:{args.port}", flush=True)
  # Model threads are not daemons and TF holds on to SIGTERM: exit at once on Ctrl+C / kill.
  for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, lambda *_: os._exit(0))
  web.run_app(app=web_app, host="127.0.0.1", port=args.port, print=None, handle_signals=False)
  os._exit(0)


if __name__ == "__main__":
  main()
