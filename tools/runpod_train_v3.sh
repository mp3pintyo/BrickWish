#!/bin/bash
# Trains the v3 colour model on a RunPod GPU pod, continuing from v2: captions with part colours (trunk, roof, legs;
# tools/make_objaverse_captions.py) and recoloured copies of two-colour objects (tools/recolor_objaverse.py),
# both built and translated locally beforehand; 2 epochs instead of 1.
# Run detached inside the pod:
#   cd /workspace/bg && nohup bash tools/runpod_train_v3.sh > train.log 2>&1 &
# Packages: installed beforehand (uv, offline wheels). Expects in /workspace/bg:
#   src/ tools/ data/{objaverse_bricks_v3,objaverse_captions_v3,captions_hu_train}.jsonl models/v2/ (v2 best)
set -euo pipefail
cd /workspace/bg
export PYTHONPATH=src:tools HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0
python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

RESUME=""
[ -f runs/v3/last/trainer_state.pt ] && RESUME="--resume"
python tools/train_compact.py --base models/v2 --out runs/v3 --colors \
  --objaverse data/objaverse_bricks_v3.jsonl --objaverse_captions data/objaverse_captions_v3.jsonl \
  --extra_captions data/captions_hu_train.jsonl --languages en,hu \
  --max_captions 2 --max_extra 1 --augment 0.5 --epochs 2 --lr 1e-4 \
  --tokens_per_batch 8192 --grad_accum 4 --grad_ckpt $RESUME

echo TRAINING_DONE
