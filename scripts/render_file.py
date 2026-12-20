"""Render a video from the command line: python scripts/render_file.py IN.mp4 [split] [mode] [--sweep]"""
import os, pathlib, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnmlive.engine import Engine
from gnmlive.render import RenderJob, Settings, new_job_dir
src = pathlib.Path(sys.argv[1]).resolve()
split = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
mode = sys.argv[3] if len(sys.argv) > 3 else "plaster"
base = Engine()
job = RenderJob(base, base.topology(), src, new_job_dir(pathlib.Path(__file__).resolve().parent.parent / "renders"),
                Settings(split=split, mode=mode, sweep="--sweep" in sys.argv))
t0 = time.time()
job.start()
while job.thread.is_alive():
  time.sleep(1)
  s = job.status()
  print(f"\r{s['state']} {s['frame']}/{s['frames']} eta {s['eta']}", end="", flush=True)
print("\n", job.status(), f"{time.time() - t0:.1f}s")
