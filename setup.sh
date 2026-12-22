#!/bin/zsh
# GNM Live setup: fetches Google's GNM code, builds a Python 3.12 environment, installs deps.
# Model weights (~2 GB) download automatically the first time you run ./run.sh.
set -e
cd "$(dirname "$0")"

if ! command -v uv >/dev/null; then
  echo "This setup uses uv (a fast Python installer). Install it with:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi
command -v ffmpeg >/dev/null || echo "Note: rendering video files needs ffmpeg (brew install ffmpeg). Live mode works without it."

echo "Fetching Google's GNM (vendor/GNM)..."
git submodule update --init

echo "Creating the Python 3.12 environment (.venv)..."
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e "vendor/GNM[predict]" aiohttp moderngl pillow-heif

echo
echo "Done. Start GNM Live with ./run.sh, then open http://localhost:8765 in Chrome."
