#!/bin/bash
# Run both experiments on a shared GPU server (the college HPC).
#   bash kernel_agent/hpc/run_all.sh serve       # start gpt-oss-20b with vLLM (tmux: ka_vllm)
#   bash kernel_agent/hpc/run_all.sh map         # LLM picks situation -> principle (majority of 5)
#   bash kernel_agent/hpc/run_all.sh run         # Part 3 + Part 1 teacher data (tmux: ka_p3, ka_p1)
#   bash kernel_agent/hpc/run_all.sh status
# Everything lives under $W (/home is full there); caches are redirected too.
set -euo pipefail
W=${W:-/tmp/gpu_research}   # ~/gpu_research links here (/home is full)
REPO=$W/fyp
MODEL_DIR=$W/gpt-oss-20b
PORT=${PORT:-8011}
ENV="export XDG_CACHE_HOME=$W/cache HF_HOME=$W/hf VLLM_CACHE_ROOT=$W/vllm_cache TRITON_CACHE_DIR=$W/triton_cache \
TORCHINDUCTOR_CACHE_DIR=$W/inductor_cache KA_SHARED_GPU=1 KA_GPU_LOCK=$W/gpu.lock \
LLM_BASE_URL=http://127.0.0.1:$PORT/v1 LLM_MODEL=gpt-oss-20b LLM_API_KEY=EMPTY PYTHONUNBUFFERED=1 PYTHONPATH=$W/pylib SETUPTOOLS_USE_DISTUTILS=stdlib"

case "${1:-status}" in
serve)
  # 0.30 x 96 GB = ~29 GB (weights ~13 GB + KV cache); the account's cap on this shared GPU is ~50 GB.
  tmux new -d -s ka_vllm "$ENV; cd $W && vllm serve $MODEL_DIR --served-model-name gpt-oss-20b \
    --gpu-memory-utilization 0.30 --max-model-len 32768 --max-num-seqs 16 --port $PORT > $W/vllm.log 2>&1"
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && { echo "vLLM up"; exit 0; }
    sleep 5
  done
  echo "vLLM did not come up; see $W/vllm.log"; tail -30 $W/vllm.log; exit 1 ;;
map)
  eval "$ENV"; cd $REPO
  python3 -c "from kernel_agent.principles import build_map; import json; print(json.dumps(build_map(), indent=1))" ;;
run)
  cd $REPO
  # Part 3: 20 held-out tasks x 4 arms x 2 seeds x 3 turns
  tmux new -d -s ka_p3 "$ENV; cd $REPO && python3 -m kernel_agent.loop --experiment principles --tasks eval \
    --arms plain,principle,random,engineering --seeds 0,1 --turns 3 --workers 8 > $W/p3.log 2>&1"
  # Part 1 teacher data: 79 training tasks x 2 seeds x 3 turns, plain agent; correct kernels become the dataset
  tmux new -d -s ka_p1 "$ENV; cd $REPO && python3 -m kernel_agent.loop --experiment distill_teacher --tasks train \
    --arms plain --seeds 0,1 --turns 3 --workers 8 > $W/p1.log 2>&1"
  echo "started ka_p3, ka_p1" ;;
status)
  tmux ls 2>/dev/null || true
  for f in $W/p3.log $W/p1.log; do [ -f $f ] && { echo "== $f"; tail -2 $f; }; done
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader ;;
esac
