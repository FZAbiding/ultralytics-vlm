#!/usr/bin/env bash
set -euo pipefail

: "${1:?Usage: bash reproduce.sh OUTPUT_DIRECTORY}"
root=$(realpath -m -- "$1")
weights=$(realpath -m -- "${VLX_WEIGHTS:-/var/tmp/$(id -un)-vlx-seek}")
export PYTHONPATH="$(realpath -m -- "${VLX_SRC:-$HOME/src/VLX-Seek}")${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd -- "$(dirname -- "$0")"

mamba run -n ultralytics-vlm-ego python demo.py prepare --root "$root"
mamba run -n ultralytics-vlm-ego python demo.py annotate --model vlm-4b --root "$root"
for stage in proposals infer report; do
    mamba run -n vlx-seek-ego python vlx_ablation.py "$stage" --root "$root" --weights "$weights"
done
if [[ ! -f "$root/official-vs-vlx/vlx-timings.json" ]]; then
    mamba run -n vlx-seek-ego python pose_comparison.py timing --root "$root" --weights "$weights"
fi
mamba run -n ultralytics-vlm-ego python pose_comparison.py report --root "$root"
printf 'Model comparison: %s/official-vs-vlx/index.html\nProposal ablation: %s/vlx-seek-ablation-2fps/index.html\n' "$root" "$root"
