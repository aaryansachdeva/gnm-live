"""Offline render: a pre-recorded video in, the same video with the GNM head comped on the B side
of the split out (original resolution, frame rate and audio).

Pass 1 samples frames across the whole clip to estimate one identity, so the head is right from
the first frame (no "learning" morph in the export). Pass 2 runs landmarks + GMR on every frame
(no async shortcuts offline), PnP pose with the live filters on video time, then composites on
the GPU and pipes RGB frames to ffmpeg (libx264) with the source audio muxed back in.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import pathlib
import subprocess
import threading
import time
import uuid

import cv2
import numpy as np

from gnmlive.engine import Engine
from gnmlive.glrender import Compositor

log = logging.getLogger("gnmlive.render")

PROCESS_MAX_SIDE = 960  # models see frames at most this big, like the live path
IDENTITY_SAMPLES = 40


@dataclasses.dataclass
class Settings:
  split: float = 0.5
  mode: str = "plaster"
  sweep: bool = False
  line: bool = True


@dataclasses.dataclass
class Probe:
  width: int
  height: int
  fps: float
  frames: int
  hdr: int  # 0 SDR, 1 HLG, 2 PQ
  has_audio: bool


def probe(path: pathlib.Path) -> Probe:
  out = subprocess.run(
      ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
      capture_output=True, text=True, check=True,
  )
  info = json.loads(out.stdout)
  video = next(s for s in info["streams"] if s.get("codec_type") == "video")
  w, h = int(video["width"]), int(video["height"])
  rotation = 0
  for side in video.get("side_data_list", []):
    if "rotation" in side:
      rotation = int(side["rotation"])
  rotation = int(video.get("tags", {}).get("rotate", rotation))
  if abs(rotation) % 180 == 90:
    w, h = h, w  # ffmpeg auto-rotates while decoding
  num, den = (video.get("avg_frame_rate") or video.get("r_frame_rate") or "30/1").split("/")
  fps = float(num) / float(den) if float(den) else 30.0
  if not 1 <= fps <= 240:
    fps = 30.0
  duration = float(video.get("duration") or info.get("format", {}).get("duration") or 0)
  frames = int(video.get("nb_frames") or 0) or int(round(duration * fps))
  transfer = video.get("color_transfer", "")
  hdr = 1 if transfer == "arib-std-b67" else 2 if transfer == "smpte2084" else 0
  has_audio = any(s.get("codec_type") == "audio" for s in info["streams"])
  return Probe(w, h, fps, max(frames, 1), hdr, has_audio)


def _decoder(path: pathlib.Path, p: Probe, size: tuple[int, int] | None = None, sixteen: bool = False):
  w, h = size or (p.width, p.height)
  vf = [f"scale={w}:{h}:flags=area"] if size else []
  if sixteen:
    vf = [f"scale={w}:{h}:in_color_matrix=bt2020:in_range=tv:out_range=pc"]
  cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough"]
  if vf:
    cmd += ["-vf", ",".join(vf)]
  cmd += ["-f", "rawvideo", "-pix_fmt", "rgb48le" if sixteen else "rgb24", "-"]
  proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8)
  bpp = 6 if sixteen else 3
  frame_bytes = w * h * bpp

  def frames():
    try:
      while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
          return
        arr = np.frombuffer(buf, np.uint16 if sixteen else np.uint8).reshape(h, w, 3)
        yield arr
    finally:
      proc.kill()
      proc.wait()

  return frames()


class RenderJob:

  def __init__(self, base: Engine, topology: dict, src: pathlib.Path, out_dir: pathlib.Path, settings: Settings):
    self.id = out_dir.name
    self.base = base
    self.topology = topology
    self.src = src
    self.out_dir = out_dir
    self.out = out_dir / "gnm-live.mp4"
    self.settings = settings
    self.state = "queued"
    self.frame = 0
    self.frames = 0
    self.error = ""
    self.started = time.time()
    self.render_started: float | None = None
    self.cancelled = False
    self.thread = threading.Thread(target=self._run, name=f"render-{self.id}", daemon=True)

  def start(self) -> None:
    self.thread.start()

  def status(self) -> dict:
    eta = None
    if self.state == "rendering" and self.render_started and self.frame > 5:
      rate = self.frame / max(time.time() - self.render_started, 1e-3)
      eta = max(0.0, (self.frames - self.frame) / rate)
    return {
        "id": self.id, "state": self.state, "frame": self.frame, "frames": self.frames,
        "eta": None if eta is None else round(eta), "error": self.error,
        "url": f"/renders/{self.id}/{self.out.name}" if self.state == "done" else None,
    }

  # ------------------------------------------------------------------ work
  def _run(self) -> None:
    try:
      self._render()
    except Exception as exc:  # noqa: BLE001  surface any failure to the page
      log.exception("render %s failed", self.id)
      self.state = "error"
      self.error = str(exc) or type(exc).__name__

  def _render(self) -> None:
    p = probe(self.src)
    self.frames = p.frames
    scale = min(1.0, PROCESS_MAX_SIDE / max(p.width, p.height))
    pw, ph = max(2, int(round(p.width * scale / 2)) * 2), max(2, int(round(p.height * scale / 2)) * 2)
    ow, oh = p.width - p.width % 2, p.height - p.height % 2  # yuv420p needs even sizes
    eng = self.base.fork()

    # Pass 1: one identity from frames across the clip.
    self.state = "identity"
    step = max(1, p.frames // IDENTITY_SAMPLES)
    total, weight = None, 0.0
    for i, small in enumerate(_decoder(self.src, p, (pw, ph))):
      if self.cancelled:
        return self._cancel()
      if i % step:
        continue
      self.frame = i
      got = eng.identity_sample(np.ascontiguousarray(small))
      if got is None:
        continue
      ident, conf = got
      total = conf * ident if total is None else total + conf * ident
      weight += conf
    if total is None:
      raise RuntimeError("No face found in this video. Try a clip where your face is clearly visible.")
    eng.reset()
    eng.lock_identity(total / weight)

    # Pass 2: every frame.
    self.state = "rendering"
    self.frame = 0
    self.render_started = time.time()
    comp = Compositor(self.topology, ow, oh, hdr=p.hdr)
    k0 = Engine.intrinsics(pw, ph)
    sx, sy = ow / pw, oh / ph
    k_out = (k0[0, 0] * sx, k0[1, 1] * sy, k0[0, 2] * sx, k0[1, 2] * sy)
    enc = self._encoder(ow, oh, p)
    sixteen = p.hdr != 0
    small_src = _decoder(self.src, p, (pw, ph))
    try:
      for i, full in enumerate(_decoder(self.src, p, sixteen=sixteen) if not sixteen
                               else _decoder(self.src, p, (p.width, p.height), sixteen=True)):
        if self.cancelled:
          enc.kill()
          return self._cancel()
        small = next(small_src, None)
        if small is None:
          break
        small = np.ascontiguousarray(small)
        t = i / p.fps
        tr = eng.track(small, now=t)
        if tr.face:
          eng.regress(small, tr)
        r = eng.solve(tr)
        split = self.settings.split
        if self.settings.sweep:
          split = 0.5 + 0.4 * math.sin(t / 1.4)
        frame = full[:oh, :ow]
        rgb = comp.render(
            frame, r.vertices if r.face else None, r.pose if r.face else None, k_out,
            split, self.settings.mode, self.settings.line,
        )
        enc.stdin.write(rgb.tobytes())
        self.frame = i + 1
      self.frames = max(self.frame, 1)
      self.state = "encoding"
      enc.stdin.close()
      if enc.wait() != 0:
        raise RuntimeError("ffmpeg could not encode the video: " + enc.stderr.read().decode()[-400:])
      self.state = "done"
      log.info("render %s done: %d frames in %.1fs", self.id, self.frame, time.time() - self.started)
    finally:
      comp.release()
      if enc.poll() is None:
        enc.kill()

  def _encoder(self, w: int, h: int, p: Probe) -> subprocess.Popen:
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{p.fps:.6f}", "-i", "-"]
    if p.has_audio:
      cmd += ["-i", str(self.src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart+write_colr", str(self.out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

  def _cancel(self) -> None:
    self.state = "cancelled"


def new_job_dir(root: pathlib.Path) -> pathlib.Path:
  d = root / uuid.uuid4().hex[:10]
  d.mkdir(parents=True, exist_ok=True)
  return d
