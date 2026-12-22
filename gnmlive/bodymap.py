"""Exact vertex correspondence between GNM Head and the head region of GNM Body.

Google ships both with the same head topology, but the body numbers its head vertices (and lays
out its face UVs) differently, so nothing lines up by index. With identical quad connectivity
the map follows from one matched quad: walk quad to quad across shared edges, each step forced
by the connectivity. One seed quad near the nose, tried in all 8 orientations; the orientation
that maps every head quad one-to-one is the answer. Cached next to the model weights.
"""

from __future__ import annotations

import collections
import pathlib

import numpy as np
from scipy.spatial import cKDTree

CACHE = pathlib.Path.home() / ".cache" / "gnmlive" / "body_head_map_v4.npy"


def _edge_quads(quads: np.ndarray) -> dict:
  """(min, max) vertex pair -> quads sharing that edge."""
  table = collections.defaultdict(list)
  for qi, q in enumerate(quads):
    for k in range(4):
      a, b = int(q[k]), int(q[(k + 1) % 4])
      table[(a, b) if a < b else (b, a)].append(qi)
  return table


def _walk(hq, bq, h_edges, b_edges, seed_h, seed_b, order):
  """Map the connected piece around seed_h. Returns (vertex map, quad map) or None on conflict."""
  vmap: dict[int, int] = {}
  qmap: dict[int, int] = {}
  queue = collections.deque([(seed_h, seed_b, order)])
  while queue:
    h, b, aligned = queue.popleft()  # aligned[t] = body vertex for head quad corner t
    if h in qmap:
      if qmap[h] != b:
        return None
      continue
    qmap[h] = b
    hv = hq[h]
    for t in range(4):
      if vmap.setdefault(int(hv[t]), int(aligned[t])) != int(aligned[t]):
        return None
    for t in range(4):
      a, c = int(hv[t]), int(hv[(t + 1) % 4])
      ba, bc = int(aligned[t]), int(aligned[(t + 1) % 4])
      hn = [x for x in h_edges[(a, c) if a < c else (c, a)] if x != h]
      bn = [x for x in b_edges[(ba, bc) if ba < bc else (bc, ba)] if x != b]
      if not hn:
        continue
      if not bn:
        return None
      h2, b2 = hn[0], bn[0]
      if h2 in qmap:
        continue
      q2, p2 = list(hq[h2]), list(bq[b2])
      j = q2.index(c)
      e = 1 if q2[(j + 1) % 4] == a else -1
      k = p2.index(bc)
      d = 1 if p2[(k + 1) % 4] == ba else -1
      if p2[(k + d) % 4] != ba:
        return None
      aligned2 = [0] * 4
      for s in range(4):
        aligned2[(j + s * e) % 4] = p2[(k + s * d) % 4]
      queue.append((h2, b2, aligned2))
  return vmap, qmap


def _components(quads: np.ndarray, edges: dict) -> list[list[int]]:
  """Connected pieces of a quad mesh (skin, each eye, teeth, tongue)."""
  seen = np.zeros(len(quads), bool)
  pieces = []
  for start in range(len(quads)):
    if seen[start]:
      continue
    piece, stack = [], [start]
    seen[start] = True
    while stack:
      q = stack.pop()
      piece.append(q)
      for k in range(4):
        a, b = int(quads[q][k]), int(quads[q][(k + 1) % 4])
        for n in edges[(a, b) if a < b else (b, a)]:
          if not seen[n]:
            seen[n] = True
            stack.append(n)
    pieces.append(piece)
  return pieces


def head_to_body(head, body) -> np.ndarray:
  """index i of GNM Head -> vertex index in GNM Body (all 17,821 head vertices)."""
  if CACHE.exists():
    return np.load(CACHE)
  in_head = body.vertex_group_mask("head")
  bq_all = np.asarray(body.quads)
  bq = bq_all[in_head[bq_all].all(axis=1)]
  hq = np.asarray(head.quads)
  h_edges, b_edges = _edge_quads(hq), _edge_quads(bq)
  ht = np.asarray(head.template_vertex_positions)
  bt = np.asarray(body.template_vertex_positions)
  hidx = np.nonzero(in_head)[0]
  s = np.sqrt(((ht - ht.mean(0)) ** 2).sum() / ((bt[hidx] - bt[hidx].mean(0)) ** 2).sum())
  # Each connected piece needs its own seed: its front-most quad, matched to nearby body quads.
  h_cent = ht[hq].mean(axis=1)
  b_cent = (bt[bq].mean(axis=1) - bt[hidx].mean(0)) * s + ht.mean(0)
  tree = cKDTree(b_cent)
  out = np.full(len(ht), -1, np.int64)
  for piece in _components(hq, h_edges):
    seed_h = piece[int(np.argmax(h_cent[piece, 2]))]
    _, cands = tree.query(h_cent[seed_h], k=24)
    found = None
    for seed_b in np.atleast_1d(cands):
      p = list(bq[seed_b])
      for start in range(4):
        for d in (1, -1):
          order = [p[(start + d * t) % 4] for t in range(4)]
          got = _walk(hq, bq, h_edges, b_edges, seed_h, int(seed_b), order)
          if got is not None and len(got[1]) == len(piece):
            found = got
            break
        if found:
          break
      if found:
        break
    if found is None:
      raise RuntimeError("GNM Head and GNM Body head topologies did not match")
    for hv, bv in found[0].items():
      out[hv] = bv
  if (out < 0).any() or len(np.unique(out)) != len(out):
    raise RuntimeError("GNM Head to GNM Body map is incomplete")
  CACHE.parent.mkdir(parents=True, exist_ok=True)
  np.save(CACHE, out)
  return out
