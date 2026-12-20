"""Benchmark GNM Prediction models on this Mac (CPU vs GPU, per preset)."""
import glob
import os
import sys
import time

import mediapy as media
import numpy as np

from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy

V4, HEAD = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
samples = sorted(glob.glob(f"{ROOT}/vendor/GNM/gnm/prediction/fitter/sample_data/single_image/*"))
img_path = next(p for p in samples if p.lower().endswith((".jpg", ".jpeg", ".png")))
image = media.read_image(img_path)[..., :3]
print("image", img_path, image.shape, flush=True)


def timeit(fn, n=8):
  fn()  # warm
  t = time.perf_counter()
  for _ in range(n):
    fn()
  return (time.perf_counter() - t) / n * 1000


def try_accel(make, accel):
  try:
    return make(accel)
  except Exception as e:  # noqa: BLE001
    print(f"  {accel}: load failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    return None


accels = sys.argv[1:] or ["cpu", "gpu"]
roi = None
for preset in (catalog.LandmarkModelPreset.EDGE_XXS, catalog.LandmarkModelPreset.VIT_LARGE):
  for accel in accels:
    t0 = time.perf_counter()
    m = try_accel(lambda a: landmarks.LandmarkModel.from_remote(V4, HEAD, preset=preset, accelerator=a), accel)
    if m is None:
      continue
    print(f"GLR {preset.name} {accel}: load {time.perf_counter()-t0:.1f}s", flush=True)
    if roi is None:
      det = iterative_detector.IterativeDetector(model=m)
      t1 = time.perf_counter()
      boxes = det.predict_from_image(image)
      print(f"  detector {1000*(time.perf_counter()-t1):.0f} ms, boxes {len(boxes)}", flush=True)
      box = boxes[0]
    r = m.roi_from_box(box)
    try:
      ms = timeit(lambda: m.predict_from_image(image, roi=r, refinement_steps=0))
      print(f"  predict {ms:.1f} ms", flush=True)
    except Exception as e:  # noqa: BLE001
      print(f"  predict failed: {type(e).__name__}: {str(e)[:200]}", flush=True)

for accel in accels:
  t0 = time.perf_counter()
  g = try_accel(lambda a: gmr.GMRModel.from_remote(V4, HEAD, preset=catalog.GMRModelPreset.VIT_LARGE, accelerator=a), accel)
  if g is None:
    continue
  print(f"GMR {accel}: load {time.perf_counter()-t0:.1f}s", flush=True)
  r = g.roi_from_box(box)
  try:
    ms = timeit(lambda: g.predict_from_rois([image], [r]), n=4)
    print(f"  predict {ms:.1f} ms", flush=True)
  except Exception as e:  # noqa: BLE001
    print(f"  predict failed: {type(e).__name__}: {str(e)[:200]}", flush=True)

model = gnm_numpy.GNM.from_remote(version=V4, variant=HEAD)
p = g.predict_from_rois([image], [r])
ms = timeit(lambda: model(identity=p.identity[0], expression=p.expression[0], rotations=p.rotations[0], translation=p.translation[0]))
print(f"GNM numpy eval {ms:.1f} ms")
