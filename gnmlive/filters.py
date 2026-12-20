"""One Euro filters (Casiez et al. 2012): low jitter when still, low lag when moving."""

from __future__ import annotations

import math

import numpy as np


class OneEuro:
  """Per-element One Euro over a numpy array. `beta` is in units of the signal per second."""

  def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
    self.min_cutoff = min_cutoff
    self.beta = beta
    self.d_cutoff = d_cutoff
    self.x: np.ndarray | None = None
    self.dx: np.ndarray | None = None
    self.t: float | None = None

  def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if self.x is None or self.x.shape != x.shape or self.t is None:
      self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
      return x.astype(np.float32)
    dt = max(t - self.t, 1e-3)
    self.t = t
    dx = (x - self.x) / dt
    a_d = _alpha(self.d_cutoff, dt)
    self.dx = a_d * dx + (1 - a_d) * self.dx
    cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
    a = 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))
    self.x = a * x + (1 - a) * self.x
    return self.x.astype(np.float32)


class QuatOneEuro:
  """One Euro on a unit quaternion (w, x, y, z), kept in one hemisphere so q and -q
  (the same rotation) never average through zero. Speed is angular, rad/s."""

  def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
    self.min_cutoff = min_cutoff
    self.beta = beta
    self.d_cutoff = d_cutoff
    self.q: np.ndarray | None = None
    self.speed = 0.0
    self.t: float | None = None

  def __call__(self, q: np.ndarray, t: float) -> np.ndarray:
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q)
    if self.q is None or self.t is None:
      self.q, self.t = q, t
      return q
    if np.dot(q, self.q) < 0:
      q = -q
    dt = max(t - self.t, 1e-3)
    self.t = t
    angle = 2.0 * math.acos(min(1.0, abs(float(np.dot(q, self.q)))))
    a_d = _alpha(self.d_cutoff, dt)
    self.speed = a_d * (angle / dt) + (1 - a_d) * self.speed
    a = _alpha(self.min_cutoff + self.beta * self.speed, dt)
    out = (1 - a) * self.q + a * q  # nlerp; fine for per-frame steps
    self.q = out / np.linalg.norm(out)
    return self.q


def _alpha(cutoff: float, dt: float) -> float:
  return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))
