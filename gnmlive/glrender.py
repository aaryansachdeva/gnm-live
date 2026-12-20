"""Offscreen OpenGL compositor for offline renders (moderngl, runs on the Metal-backed GL).

One output frame = the source frame (HDR HLG/PQ tonemapped to SDR in the shader when needed)
+ the GNM head drawn with the source camera's intrinsics, clipped to the B side of the split
+ the split line. The plaster shading mirrors the page's three.js look: hemisphere + key + rim,
Lambert, Khronos PBR Neutral tone mapping, sRGB output.
"""

from __future__ import annotations

import math

import moderngl
import numpy as np

REGION_COLORS = ["#f2ede3", "#ebe6dc", "#3557d6", "#0b1446", "#f4efe2", "#6e4c55"]
CHALK = "#f4efe6"

_COMMON = """
vec3 srgb_to_linear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 linear_to_srgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
vec3 neutral_tonemap(vec3 color) {
  const float start = 0.8 - 0.04;
  const float desat = 0.15;
  float x = min(color.r, min(color.g, color.b));
  float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  color -= offset;
  float peak = max(color.r, max(color.g, color.b));
  if (peak < start) return color;
  float d = 1.0 - start;
  float new_peak = 1.0 - d * d / (peak + d - start);
  color *= new_peak / peak;
  float g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
  return mix(color, vec3(new_peak), g);
}
"""

_BG_VS = """
#version 330
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }
"""

_BG_FS = """
#version 330
uniform sampler2D tex8;
uniform usampler2D tex16;
uniform int hdr;      // 0 SDR (8-bit), 1 HLG, 2 PQ (16-bit)
uniform int out_h;
out vec4 frag;
""" + _COMMON + """
vec3 bt2020_to_bt709(vec3 c) {
  return mat3(1.6605, -0.1246, -0.0182,
              -0.5876, 1.1329, -0.1006,
              -0.0728, -0.0083, 1.1187) * c;
}
float hlg_inv_oetf(float e) {
  const float a = 0.17883277, b = 0.28466892, c = 0.55991073;
  return e <= 0.5 ? e * e / 3.0 : (exp((e - c) / a) + b) / 12.0;
}
vec3 pq_eotf(vec3 e) {
  const float m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
  vec3 p = pow(max(e, 0.0), vec3(1.0 / m2));
  return pow(max(p - c1, 0.0) / (c2 - c3 * p), vec3(1.0 / m1)) * 10000.0;
}
void main() {
  ivec2 px = ivec2(int(gl_FragCoord.x), out_h - 1 - int(gl_FragCoord.y));
  if (hdr == 0) { frag = vec4(texelFetch(tex8, px, 0).rgb, 1.0); return; }
  vec3 e = vec3(texelFetch(tex16, px, 0).rgb) / 65535.0;
  vec3 nits;
  if (hdr == 1) {
    vec3 s = vec3(hlg_inv_oetf(e.r), hlg_inv_oetf(e.g), hlg_inv_oetf(e.b));
    float ys = dot(s, vec3(0.2627, 0.6780, 0.0593));
    nits = s * pow(max(ys, 1e-6), 0.2) * 1000.0;  // HLG OOTF, 1000 nit display
  } else {
    nits = pq_eotf(e);
  }
  vec3 lin = bt2020_to_bt709(nits / 203.0);       // 203 nits = SDR reference white
  frag = vec4(linear_to_srgb(neutral_tonemap(max(lin, 0.0))), 1.0);
}
"""

_HEAD_VS = """
#version 330
uniform mat4 pose;          // OpenCV camera from head
uniform vec4 k;             // fx, fy, cx, cy in output pixels
uniform vec2 size;          // output width, height
uniform float point_size;
in vec3 pos;
in vec3 normal;
in vec4 color;
out vec3 v_normal;
out vec4 v_color;
void main() {
  vec4 cam = pose * vec4(pos, 1.0);
  float z = cam.z;
  float u = k.x * cam.x / z + k.z;
  float v = k.y * cam.y / z + k.w;
  const float n = 0.02, f = 10.0;
  float z_ndc = ((f + n) - 2.0 * f * n / z) / (f - n);
  gl_Position = vec4((u / size.x * 2.0 - 1.0) * z, (1.0 - v / size.y * 2.0) * z, z_ndc * z, z);
  v_normal = mat3(pose) * normal;
  v_color = color;
  gl_PointSize = point_size;
}
"""

_PLASTER_FS = """
#version 330
in vec3 v_normal;
in vec4 v_color;
uniform vec3 sky;
uniform vec3 ground;
uniform vec3 key_dir;
uniform vec3 key_col;
uniform vec3 rim_dir;
uniform vec3 rim_col;
out vec4 frag;
""" + _COMMON + """
void main() {
  vec3 n = normalize(v_normal);
  // OpenCV camera space: up is -y.
  vec3 hemi = mix(ground, sky, 0.5 * dot(n, vec3(0.0, -1.0, 0.0)) + 0.5);
  vec3 light = hemi + key_col * max(dot(n, key_dir), 0.0) + rim_col * max(dot(n, rim_dir), 0.0);
  vec3 lin = srgb_to_linear(v_color.rgb) * light / 3.14159265;
  frag = vec4(linear_to_srgb(neutral_tonemap(lin)), v_color.a);
}
"""

_FLAT_FS = """
#version 330
in vec4 v_color;
uniform int round_points;
out vec4 frag;
void main() {
  if (round_points == 1 && length(gl_PointCoord - 0.5) > 0.5) discard;
  frag = v_color;
}
"""


def _hex(c: str) -> np.ndarray:
  return np.array([int(c[i:i + 2], 16) / 255.0 for i in (1, 3, 5)], np.float32)


def _srgb_lin(c: np.ndarray) -> np.ndarray:
  return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _three_dir(x: float, y: float, z: float) -> tuple[float, float, float]:
  """A three.js light position (y up, z toward viewer) as a unit vector in OpenCV camera space."""
  v = np.array([x, -y, -z], np.float64)
  v /= np.linalg.norm(v)
  return tuple(float(a) for a in v)


class Compositor:

  def __init__(self, topology: dict, width: int, height: int, hdr: int = 0, samples: int = 4):
    self.w, self.h, self.hdr = width, height, hdr
    self.ctx = moderngl.create_standalone_context(require=330)
    ctx = self.ctx
    self.fbo_ms = ctx.framebuffer(
        color_attachments=[ctx.renderbuffer((width, height), 4, samples=samples)],
        depth_attachment=ctx.depth_renderbuffer((width, height), samples=samples),
    )
    self.fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((width, height), 4)])

    # Background quad and source texture.
    self.bg = ctx.program(vertex_shader=_BG_VS, fragment_shader=_BG_FS)
    quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
    self.bg_vao = ctx.vertex_array(self.bg, [(quad, "2f", "pos")])
    self.tex = None
    # Bind a 1x1 texture to the sampler this clip does not use; macOS GL warns otherwise.
    if hdr:
      self._dummy = ctx.texture((1, 1), 3, dtype="f1")
      self._dummy.use(location=0)
    else:
      self._dummy = ctx.texture((1, 1), 3, dtype="u2")
      self._dummy.use(location=1)
    self.bg["hdr"].value = hdr
    self.bg["out_h"].value = height
    if "tex8" in self.bg:
      self.bg["tex8"].value = 0
    if "tex16" in self.bg:
      self.bg["tex16"].value = 1

    # Head geometry (positions + normals updated per frame).
    tris = np.asarray(topology["triangles"], np.uint32).reshape(-1, 3)
    self.tris = tris
    n = len(topology["template"]) // 3 if np.ndim(topology["template"]) == 1 else len(topology["template"])
    self.n = n
    region = np.asarray(topology["region"]).astype(int)
    fade = np.asarray(topology["fade"], np.float32)
    palette = np.stack([_hex(c) for c in REGION_COLORS])
    colors = np.concatenate([palette[region], fade[:, None]], axis=1).astype(np.float32)
    chalk = _hex(CHALK)
    wire_col = np.concatenate([np.tile(chalk, (n, 1)), (0.62 * fade)[:, None]], axis=1).astype(np.float32)
    point_col = np.concatenate([np.tile(chalk, (n, 1)), (0.9 * fade)[:, None]], axis=1).astype(np.float32)

    self.pos_buf = ctx.buffer(reserve=n * 12, dynamic=True)
    self.nrm_buf = ctx.buffer(reserve=n * 12, dynamic=True)
    col_buf = ctx.buffer(colors.tobytes())
    wire_buf = ctx.buffer(wire_col.tobytes())
    point_buf = ctx.buffer(point_col.tobytes())
    tri_ibo = ctx.buffer(tris.astype(np.uint32).tobytes())
    edge_ibo = ctx.buffer(np.asarray(topology["edges"], np.uint32).tobytes())

    self.plaster = ctx.program(vertex_shader=_HEAD_VS, fragment_shader=_PLASTER_FS)
    self.flat = ctx.program(vertex_shader=_HEAD_VS, fragment_shader=_FLAT_FS)
    self.plaster_vao = ctx.vertex_array(
        self.plaster, [(self.pos_buf, "3f", "pos"), (self.nrm_buf, "3f", "normal"), (col_buf, "4f", "color")], tri_ibo)
    self.depth_vao = ctx.vertex_array(self.flat, [(self.pos_buf, "3f", "pos"), (col_buf, "4f", "color")], tri_ibo)
    self.wire_vao = ctx.vertex_array(self.flat, [(self.pos_buf, "3f", "pos"), (wire_buf, "4f", "color")], edge_ibo)
    self.point_vao = ctx.vertex_array(self.flat, [(self.pos_buf, "3f", "pos"), (point_buf, "4f", "color")])

    # Lights, matching web/js/comp.js (three.js intensities are linear; colours sRGB).
    p = self.plaster
    p["sky"].value = tuple(_srgb_lin(_hex("#f6f1e8")) * 1.1)
    p["ground"].value = tuple(_srgb_lin(_hex("#56618e")) * 1.1)
    p["key_dir"].value = _three_dir(-0.5, 0.6, 0.6)
    p["key_col"].value = tuple(_srgb_lin(_hex("#fff2e0")) * 2.4)
    p["rim_dir"].value = _three_dir(0.8, 0.3, -1.6)
    p["rim_col"].value = tuple(_srgb_lin(_hex("#d2daf7")) * 1.4)
    for prog in (self.plaster, self.flat):
      prog["size"].value = (float(width), float(height))
      prog["point_size"].value = 2.1 * height / 900.0

    # Split line quad (drawn in pixels via a tiny program).
    self.line = ctx.program(
        vertex_shader="#version 330\nin vec2 pos; void main(){ gl_Position = vec4(pos, 0.0, 1.0); }",
        fragment_shader="#version 330\nuniform vec4 col; out vec4 frag; void main(){ frag = col; }",
    )
    self.line_buf = ctx.buffer(reserve=8 * 4, dynamic=True)
    self.line_vao = ctx.vertex_array(self.line, [(self.line_buf, "2f", "pos")])
    self.line["col"].value = (*_hex(CHALK), 1.0)

  # ------------------------------------------------------------------ per frame
  def set_frame(self, frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    if self.tex is None:
      if self.hdr:
        self.tex = self.ctx.texture((w, h), 3, dtype="u2")
      else:
        self.tex = self.ctx.texture((w, h), 3, dtype="f1")
      self.tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    self.tex.write(np.ascontiguousarray(frame).tobytes())

  def render(self, frame: np.ndarray, vertices: np.ndarray | None, pose: np.ndarray | None,
             k: tuple[float, float, float, float] | None, split: float, mode: str = "plaster",
             line: bool = True) -> np.ndarray:
    ctx = self.ctx
    self.set_frame(frame)
    self.fbo_ms.use()
    ctx.viewport = (0, 0, self.w, self.h)
    self.fbo_ms.scissor = None
    ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
    ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
    self.tex.use(location=1 if self.hdr else 0)
    self.bg_vao.render(moderngl.TRIANGLE_STRIP)

    x0 = int(round(split * self.w))
    if vertices is not None and pose is not None and x0 < self.w:
      self._upload(vertices)
      for prog in (self.plaster, self.flat):
        prog["pose"].write(np.ascontiguousarray(pose.T, np.float32).tobytes())  # column-major
        prog["k"].value = tuple(float(a) for a in k)
      self.fbo_ms.scissor = (x0, 0, self.w - x0, self.h)
      ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
      ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
      if mode == "plaster":
        self.plaster_vao.render(moderngl.TRIANGLES)
      else:
        # Depth-only pass so wire and points hide the far side of the head.
        ctx.polygon_offset = 1.0, 1.0
        self.fbo_ms.color_mask = (False, False, False, False)
        self.depth_vao.render(moderngl.TRIANGLES)
        self.fbo_ms.color_mask = (True, True, True, True)
        ctx.polygon_offset = 0.0, 0.0
        if mode == "wire":
          self.wire_vao.render(moderngl.LINES)
        else:
          ctx.enable(moderngl.PROGRAM_POINT_SIZE)
          self.flat["round_points"].value = 1
          self.point_vao.render(moderngl.POINTS)
          self.flat["round_points"].value = 0
      self.fbo_ms.scissor = None
      ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)

    if line and 0 < x0 < self.w:
      half = max(1.0, self.h / 1080.0)  # ~2 px at 1080p
      xa = (x0 - half) / self.w * 2 - 1
      xb = (x0 + half) / self.w * 2 - 1
      self.line_buf.write(np.array([xa, -1, xb, -1, xa, 1, xb, 1], np.float32).tobytes())
      self.line_vao.render(moderngl.TRIANGLE_STRIP)

    ctx.copy_framebuffer(self.fbo, self.fbo_ms)
    raw = self.fbo.read(components=3, alignment=1)
    return np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3)[::-1]

  def _upload(self, v: np.ndarray) -> None:
    v = np.ascontiguousarray(v, np.float32)
    t = self.tris
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    fn = np.cross(b - a, c - a)  # area-weighted, like three's computeVertexNormals
    idx = t.ravel()
    nrm = np.stack([np.bincount(idx, weights=np.repeat(fn[:, i], 3), minlength=self.n) for i in range(3)], axis=1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    self.pos_buf.write(v.tobytes())
    self.nrm_buf.write(nrm.astype(np.float32).tobytes())

  def release(self) -> None:
    self.ctx.release()
