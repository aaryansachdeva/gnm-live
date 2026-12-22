"""Accurate face shape from photos with Google's full GNM Prediction pipeline.

GLR (vit_large) finds 729 dense landmarks, GMR (vit_large) gives a first identity, expression and
pose, a PnP step places the camera, then the Fitter optimises the GNM Head against the landmarks.
One photo uses Google's single-image preset; several photos share one identity (same-person
preset). We run 600 optimiser steps instead of Google's 2,000: on test photos the face lands within
about 0.6 mm of the full run, in about 18 s instead of 45 s on an Apple M-series CPU.
"""

from __future__ import annotations

import dataclasses
import logging
import threading

import numpy as np

log = logging.getLogger(__name__)

STEPS = 600
MAX_IDENTITY_RMS = 1.5  # Google's cap on GMR identities (fitter/processors/gmr.py)


def cap_identity(ident: np.ndarray) -> np.ndarray:
  """Scale an identity down to Google's RMS cap; GMR alone can overshoot into a caricature."""
  rms = float(np.sqrt(np.mean(np.square(ident))))
  return (ident * min(1.0, MAX_IDENTITY_RMS / max(rms, 1e-8))).astype(np.float32)


def _pad_to(img: np.ndarray, w: int, h: int) -> np.ndarray:
  """Centre-pad so the image centre (the fitter's principal point) stays put."""
  ih, iw = img.shape[:2]
  out = np.zeros((h, w, 3), np.uint8)
  y, x = (h - ih) // 2, (w - iw) // 2
  out[y:y + ih, x:x + iw] = img
  return out


class FaceFitter:
  """Loads lazily; one fit at a time."""

  def __init__(self):
    self._lock = threading.Lock()
    self._ready = False

  def _load(self) -> None:
    if self._ready:
      return
    from gnm.prediction import gnm_loader
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.shape import gnm_jax, gnm_numpy

    v4, head = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
    self.lm = landmarks.LandmarkModel.from_remote(version=v4, variant=head,
                                                  preset=catalog.LandmarkModelPreset.VIT_LARGE)
    self.gm = gmr.GMRModel.from_remote(version=v4, variant=head, preset=catalog.GMRModelPreset.VIT_LARGE,
                                       signature="inference_with_camera_to_image")
    self.gnm_np = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=v4, variant=head)
    self.gnm_jnp = gnm_jax.GNM.from_gnm(self.gnm_np)
    self._ready = True

  def fit(self, images: list[np.ndarray], steps: int = STEPS) -> np.ndarray:
    """RGB uint8 photos of one person -> GNM Head identity (253,). Raises ValueError if no face."""
    from gnm.prediction.fitter import collection as collection_module
    from gnm.prediction.fitter import first_order_fitter, forward
    from gnm.prediction.fitter import parameters as parameters_module
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box as box_processor
    from gnm.prediction.fitter.processors import gmr as gmr_processor
    from gnm.prediction.fitter.processors import image_io, intrinsics, landmark_weights
    from gnm.prediction.fitter.processors import landmarks as landmarks_processor
    from gnm.prediction.fitter.processors import pipeline as pipeline_module
    from gnm.prediction.fitter.processors import pnp_initializer
    from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
    from gnm.prediction.predictors.detectors import iterative_detector

    with self._lock:
      self._load()
      if len(images) > 1:
        w = max(i.shape[1] for i in images)
        h = max(i.shape[0] for i in images)
        images = [_pad_to(i, w, h) for i in images]
        scen, preset = scenario.Scenario.SINGLE_PERSON_IMAGES, presets.same_person_preset()
      else:
        scen, preset = scenario.Scenario.SINGLE_PERSON_IMAGE, presets.single_image_preset()
      stages = tuple(dataclasses.replace(s, num_steps=steps, learning_rate=presets.warmup_cosine_schedule(steps))
                     for s in preset)
      builder = collection_builder.CollectionBuilder.from_scenario(
          scen, gnm_np=self.gnm_np, image_processor=image_io.ImageProcessor.from_images(list(images)))
      gnm_jnp = self.gnm_jnp
      fitter = first_order_fitter.FirstOrderFitter(
          stages=stages,
          forward_fn=lambda p, c: forward.landmark_fitting_forward(gnm_jnp=gnm_jnp, parameters=p, collection=c),
          losses=face_losses.build_face_loss(gnm_np=self.gnm_np), verbose=False)
      pipe = pipeline_module.ProcessorPipeline(processors=(
          builder.processors[0],
          box_processor.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=self.lm)),
          landmarks_processor.DenseLandmarksProcessor(model=self.lm, refinement_steps=0),
          *builder.processors[1:],
          landmark_weights.OutOfFrameWeightsProcessor(),
          intrinsics.IntrinsicsFromImageSizeProcessor(),
          gmr_processor.GMRProcessor(model=self.gm, gnm_np=self.gnm_np),
          pnp_initializer.GNMPnPInitializer(gnm_np=self.gnm_np),
          fitter))
      try:
        _, par = pipe.process(collection_module.Collection(), parameters_module.FittingParameters())
      except Exception as exc:  # the pipeline raises assorted errors when it finds no face
        log.info("face fit failed: %s", exc)
        raise ValueError("No face found. Use a clear, front-facing photo with good light.") from exc
      ident = np.asarray(getattr(par.gnm.identity, "value", par.gnm.identity), np.float32).reshape(-1)
      if ident.shape[0] != self.gnm_np.identity_dim or not np.all(np.isfinite(ident)):
        raise ValueError("The face fit did not converge. Try a sharper, front-facing photo.")
      return ident
