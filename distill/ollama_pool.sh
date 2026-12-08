#!/bin/bash
# One Ollama server per GPU, detached from the terminal (setsid + nohup).
#   distill/ollama_pool.sh start    start servers and load the model on every GPU
#   distill/ollama_pool.sh status   show which servers answer
#   distill/ollama_pool.sh stop     stop the servers started by this script
#   distill/ollama_pool.sh hosts    print comma-separated URLs for generate.py --hosts
#
# GPUs are named by UUID, not index, so CUDA device numbering cannot point at the wrong card.
GPUS=(
  "0 GPU-af0a025f-27f3-e3f6-a550-42dc16a96784 37600"
  "1 GPU-7e1913b8-4ef2-e79a-bfd4-bd4ed8ee8e3f 37601"
  "2 GPU-1b501af0-e014-4a22-2fd5-ec5251bd662f 37602"
  "3 GPU-cabc5e5c-540a-f541-5884-239c6e44bc89 37603"
  "4 GPU-a82155b2-a93f-0f68-af23-9ecb9cce3aa1 37604"
  "5 GPU-44e64dbf-abab-7f86-4084-8cbac21f023f 37605"
  "6 GPU-c3ec1327-8870-a062-00c4-ddbe95073fd0 37606"
  "7 GPU-b8f18ee6-690e-7902-ee9f-75c39b736cb0 37607"
)
BIN=/data/ruiqi/tools/ollama/bin/ollama
export OLLAMA_MODELS=/data/ruiqi/ollama_models
LOGDIR=/data/ruiqi/project/Nectar/distill/logs
MODEL=${MODEL:-qwen3.8:27b}
PARALLEL=${PARALLEL:-8}

start() {
  mkdir -p "$LOGDIR"
  for g in "${GPUS[@]}"; do
    read -r idx uuid port <<<"$g"
    if curl -s -m 2 "http://127.0.0.1:$port/api/version" >/dev/null; then
      echo "GPU $idx: already running on port $port"; continue
    fi
    CUDA_VISIBLE_DEVICES=$uuid OLLAMA_HOST=127.0.0.1:$port OLLAMA_VULKAN=0 OLLAMA_NUM_PARALLEL=$PARALLEL \
      OLLAMA_KEEP_ALIVE=60m OLLAMA_CONTEXT_LENGTH=4096 \
      setsid nohup "$BIN" serve >"$LOGDIR/ollama_gpu$idx.log" 2>&1 < /dev/null &
    echo "GPU $idx: starting on port $port"
  done
  local warm=()
  for g in "${GPUS[@]}"; do
    read -r idx uuid port <<<"$g"
    for _ in $(seq 40); do curl -s -m 1 "http://127.0.0.1:$port/api/version" >/dev/null && break; sleep 0.5; done
    curl -s -m 900 "http://127.0.0.1:$port/api/generate" \
      -d "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"stream\":false,\"think\":false,\"options\":{\"num_predict\":1}}" >/dev/null &
    warm+=($!)
  done
  wait "${warm[@]}"
  status
}

status() {
  for g in "${GPUS[@]}"; do
    read -r idx uuid port <<<"$g"
    printf "GPU %s port %s: " "$idx" "$port"
    curl -s -m 2 "http://127.0.0.1:$port/api/ps" | python3 -c \
      "import sys,json; m=json.load(sys.stdin)['models']; print(', '.join(x['name'] for x in m) or 'up, no model loaded')" \
      2>/dev/null || echo "down"
  done
}

stop() {
  for g in "${GPUS[@]}"; do
    read -r idx uuid port <<<"$g"
    for p in $(pgrep -f "ollama serve"); do
      tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "OLLAMA_HOST=127.0.0.1:$port" && kill "$p" && echo "GPU $idx: stopped"
    done
  done
}

hosts() {
  local out=()
  for g in "${GPUS[@]}"; do
    read -r idx uuid port <<<"$g"
    curl -s -m 2 "http://127.0.0.1:$port/api/version" >/dev/null && out+=("http://127.0.0.1:$port")
  done
  (IFS=,; echo "${out[*]}")
}

"$@"
