#!/bin/bash
# Trains the colour model (v2) on a RunPod GPU pod: Objaverse captions (with Hungarian translation), then
# train_compact.py from the v1 model, then a quick check on the basic prompts. Run detached inside the pod:
#   cd /workspace/bg && nohup bash tools/runpod_train.sh > train.log 2>&1 &
# Packages: installed beforehand (uv, offline wheels). Expects in /workspace/bg: src/ tools/ data/{objaverse_bricks,captions_hu_train}.jsonl models/v1/ (v1 best)
set -euo pipefail
cd /workspace/bg
export PYTHONPATH=src:tools HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0
python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

if [ ! -s data/objaverse_captions.jsonl ]; then
  python tools/make_objaverse_captions.py --bricks data/objaverse_bricks.jsonl --out data/objaverse_captions.jsonl
fi

RESUME=""
[ -f runs/v2/last/trainer_state.pt ] && RESUME="--resume"
python tools/train_compact.py --base models/v1 --out runs/v2 --colors \
  --objaverse data/objaverse_bricks.jsonl --objaverse_captions data/objaverse_captions.jsonl \
  --extra_captions data/captions_hu_train.jsonl --languages en,hu \
  --max_captions 2 --max_extra 1 --augment 0.5 --epochs 1 --lr 1e-4 \
  --tokens_per_batch 8192 --grad_accum 4 --grad_ckpt $RESUME

echo TRAINING_DONE
