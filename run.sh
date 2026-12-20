#!/bin/zsh
# GNM Live: start the model server, then open http://localhost:8765 in Chrome.
#   ./run.sh                          small landmark model on the GPU (camera-rate)
#   ./run.sh --landmarks vit_large    sharper landmarks, slower
#   ./run.sh --accelerator cpu        if the GPU path does not work on your machine
cd "$(dirname "$0")"
if [[ ! -f .venv/bin/activate ]]; then
  echo "First run ./setup.sh to install GNM Live."
  exit 1
fi
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=2 GLOG_minloglevel=2 PYTHONWARNINGS=ignore
exec python -m gnmlive.server "$@"
