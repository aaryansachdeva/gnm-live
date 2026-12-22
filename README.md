# GNM Live

See your face the way Google's GNM does. GNM Live reads your webcam (or a video file), rebuilds
your head in 3D with Google's open-source [GNM](https://github.com/google/GNM) models, and lays
that head over your face, frame by frame. Drag a line across the video to compare: **A** is the
original, **B** is the GNM head comped on top.

- Live webcam mode at camera frame rate (30 fps on a 30 fps webcam, tested on an Apple M5 Max)
- Three looks: plaster cast, wireframe, point cloud
- Render any video file back to an MP4 with the head comped on, at full resolution with the
  original audio
- **New: GNM Body Studio.** Put your face on Google's GNM Body, shape it in real centimetres,
  and export it rigged (64 joints, 68 face shapes) for Unreal, Unity or Blender
- Everything runs on your own computer. Nothing is uploaded anywhere.

## What you need

- A Mac with Apple Silicon (this is what it was built and tested on; Linux and Windows are
  untested, see the notes at the end)
- [Google Chrome](https://www.google.com/chrome/)
- [uv](https://docs.astral.sh/uv/), a Python installer: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- [ffmpeg](https://ffmpeg.org/), only for rendering video files: `brew install ffmpeg`
- About 5 GB of free disk space (Python environment plus model weights)

## Set up

```zsh
git clone --recurse-submodules https://github.com/aaryansachdeva/gnm-live.git
cd gnm-live
./setup.sh
```

`setup.sh` fetches Google's GNM code, creates a Python 3.12 environment in `.venv`, and installs
everything. The model weights (about 2 GB) download from Google the first time you start it.

## Run

```zsh
./run.sh
```

Open http://localhost:8765 in Chrome and click **Start camera** (allow camera access when
Chrome asks). Look at the camera: after about two seconds of "Learning your face", the head
locks to your face shape and follows your expressions. Stop the server with Ctrl+C.

| Input | Does |
|---|---|
| Drag anywhere on the video | Move the A/B line (double-click centres it) |
| Left / Right arrows | Nudge the line (hold Shift for bigger steps) |
| S | Sweep the line back and forth on its own |
| 1 / 2 / 3 | Plaster, wireframe, points |
| H | Clean frame for recording: video fills the window, interface hidden |
| E | Show expression meters (68 OpenXR blendshapes, a few shown) |
| M | Mirror on or off |
| R | Learn your face again |
| D | Debug: draw the 729 tracked face points |

## Render a video file

Click **Render a video file**, or drop a video anywhere on the page. It plays with the live
comp on it so you can set things up:

1. Drag the line to choose the split (the bar shows it, for example `A 40%, B 60%`).
2. Pick plaster, wireframe or points, and turn on **Sweep the line** for an animated reveal.
3. Click **Render video**, wait for the progress bar, then **Download video**.

Renders run at full quality: the face shape is estimated from the whole clip, and every frame
gets the full model, so expressions never lag. Output keeps the original resolution, frame
rate and audio (H.264 MP4). iPhone HDR clips are converted to standard colour. A 10 second
1080p clip took about 20 seconds on an M5 Max.

Finished renders are kept in `renders/`. Delete them whenever you like.

From the command line: `source .venv/bin/activate && python scripts/render_file.py clip.mov 0.5 plaster`
(split from 0 to 1, then `plaster`, `wire` or `points`; add `--sweep` to animate the line).

## GNM Body Studio: your digital double

Open **http://localhost:8765/studio** (or **Make your 3D body** on the start screen). Built on
Google's GNM Body (released 2026-12-21, Apache 2.0): one 37,105-vertex body with head, hands,
eyes and teeth, a 64-joint rig with full fingers, and Google's 68 named face shapes.

1. **Your face:** take a photo with your webcam or add one to three photos (JPEG, PNG or iPhone
   HEIC). A quick preview lands in about a second; Google's full GNM fitter (large landmark and
   mesh models, then an optimiser against 729 dense landmarks) refines it in about 20 seconds.
   Several photos of the same person share one identity, which helps with depth. GNM Head reads your
   face and it goes onto the body (Likeness blends it in or out).
2. **Your body:** sliders in real centimetres: height, shoulder width, chest, waist, hips, leg,
   arm and torso length. Moving one shifts the others the way real bodies vary. Randomize for a
   new person.
3. **Export** for Unreal, Unity, Blender or anything else:
   - **GLB** (rigged): Blender, Unity (glTFast) and Unreal (glTF import).
   - **FBX** (rigged): needs Blender installed (free); the studio drives it in the background.
   - **OBJ**: the mesh only.
   - Options: A-pose or T-pose, Mixamo bone names (so Mixamo animations retarget) or GNM's own,
     and the 68 face shapes as blendshapes (jaw drop, smile, blink...).

Preview expressions (smile, surprise, wink, frown) and A/T pose from the viewport.

Made for screen recording: the camera frames itself (a head close-up beside your photo while you
work on the face, a slow turntable of the whole body otherwise), and every body slider draws its
tape measure on the body with the number in big type. Keys: **H** hides everything but the body,
**F** frames the face, **B** the whole body, **W** cycles the look (Plaster, Polygons with GNM's
quad mesh drawn on the body, or Wire). Drag to orbit, right-drag or Shift-drag to pan, scroll or
pinch to zoom; double-click to hand the camera back.
Record at 1280x800 or 1920x1080; the interface scales up for 1080p windows.

Limits of Google's preview model: geometry only (no hair, clothing or skin texture), and no pose
correctives yet, so extreme bends lose a little volume. The face match uses GNM Head's photo
prediction, so it captures face shape, not skin, hair or eye colour.

How it fits together: GNM Body numbers its head vertices differently from GNM Head, so
`gnmlive/bodymap.py` recovers the exact vertex map by walking the identical quad topology. The
matched head is aligned onto the body's head and faded out down the neck; body sliders move
Google's skeleton-PCA and build parameters along directions learned from sampled bodies
(`gnmlive/studio.py`). Your Discord or community link goes in `web/js/config.js`.

## How it works

**GNM Head** is a 3D model of the human head made of dials: 253 for who you are (face shape)
and 383 for what your face is doing (expression), plus joints for the neck, head and eyes.
Google built it from about 150,000 3D scans of roughly 5,000 people. The mesh has 17,821
points and includes eyes, teeth, tongue and ears.

**GNM Prediction** sets those dials from ordinary video:

1. A landmark model finds 729 points on your face, each with a confidence score.
2. A mesh regressor looks at your face and predicts all the dials in one pass.
3. An expression mapper turns the expression dials into 68 standard OpenXR blendshapes, the
   set game engines and avatar tools understand.

**What GNM Live adds on top:**

- The landmark model runs on every frame (about 5 ms). The head is positioned by matching the
  mesh to points on bone only (nose, forehead, cheekbones, ears), so moving your mouth can
  never shift the head. On test footage the overlay lands within about 2 pixels.
- The heavier mesh regressor (about 40 ms) runs on its own thread and refreshes your
  expression about 25 times a second.
- Your face shape is averaged over the first couple of seconds, then locked.
- The browser draws each result over the exact video frame it came from, so the head never
  drifts behind the video.
- Video files are rendered on the GPU with an OpenGL compositor that matches the browser's
  look, then encoded with ffmpeg.

Code map: `gnmlive/engine.py` (tracking and pose), `gnmlive/server.py` (web server and
WebSocket), `gnmlive/render.py` and `gnmlive/glrender.py` (video file rendering), `web/`
(the page, built with three.js). `scripts/` has benchmarks and diagnostics.

## Notes and troubleshooting

- **First start is slow**: the first `./run.sh` downloads about 2 GB of model weights into
  `~/.cache/gnm`.
- **Only one tab at a time**: opening GNM Live in a second tab takes over from the first.
- **Sharper but slower landmarks**: `./run.sh --landmarks vit_large`.
- **Other platforms**: the models run through Google's LiteRT, which uses the GPU when it can.
  If startup fails on your machine, try `./run.sh --accelerator cpu` (much slower).
- **Camera blocked**: click the camera icon in Chrome's address bar and allow access.

## Credits

- [GNM](https://github.com/google/GNM) by Google (Apache 2.0): the head model and all the
  prediction models. Included as a git submodule in `vendor/GNM`.
- [three.js](https://threejs.org/) (MIT), bundled in `web/vendor/`.
- [Anybody](https://fonts.google.com/specimen/Anybody) typeface (SIL Open Font License), loaded
  from Google Fonts.

GNM Live is by [Foton Labs](https://github.com/aaryansachdeva) and is released under the
Apache 2.0 licence (see `LICENSE`).
