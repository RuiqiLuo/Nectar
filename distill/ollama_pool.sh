#!/bin/bash
# Manage detached Ollama workers (setsid + nohup).
#   distill/ollama_pool.sh start    start the servers and load the model
#   distill/ollama_pool.sh status   show which servers answer
#   distill/ollama_pool.sh stop     stop the servers started by this script
#   distill/ollama_pool.sh hosts    print comma-separated URLs for generate.py --hosts

# Use stable device identifiers so the runtime's device ordering cannot change the assignment.
device_ids=$(nvidia-smi --query-gpu=uuid --format=csv,noheader) || exit 1
if [[ -z $device_ids ]]; then
  echo "No devices found for the Ollama workers." >&2
  exit 1
fi
mapfile -t devices <<<"$device_ids"
BASE_PORT=37600

BIN=/data/ruiqi/tools/ollama/bin/ollama
export OLLAMA_MODELS=/data/ruiqi/ollama_models
LOGDIR=/data/ruiqi/project/Nectar/distill/logs
MODEL=${MODEL:-qwen3.8:27b}
PARALLEL=${PARALLEL:-8}

start() {
  mkdir -p "$LOGDIR"
  for idx in "${!devices[@]}"; do
    port=$((BASE_PORT + idx))
    if curl -s -m 2 "http://127.0.0.1:$port/api/version" >/dev/null; then
      echo "Worker $idx: already running on port $port"; continue
    fi
    CUDA_VISIBLE_DEVICES=${devices[$idx]} OLLAMA_HOST=127.0.0.1:$port OLLAMA_VULKAN=0 OLLAMA_NUM_PARALLEL=$PARALLEL \
      OLLAMA_KEEP_ALIVE=60m OLLAMA_CONTEXT_LENGTH=4096 \
      setsid nohup "$BIN" serve >"$LOGDIR/ollama_gpu$idx.log" 2>&1 < /dev/null &
    echo "Worker $idx: starting on port $port"
  done
  local warm=()
  for idx in "${!devices[@]}"; do
    port=$((BASE_PORT + idx))
    for _ in $(seq 40); do curl -s -m 1 "http://127.0.0.1:$port/api/version" >/dev/null && break; sleep 0.5; done
    curl -s -m 900 "http://127.0.0.1:$port/api/generate" \
      -d "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"stream\":false,\"think\":false,\"options\":{\"num_predict\":1}}" >/dev/null &
    warm+=($!)
  done
  wait "${warm[@]}"
  status
}

status() {
  for idx in "${!devices[@]}"; do
    port=$((BASE_PORT + idx))
    printf "Worker %s port %s: " "$idx" "$port"
    curl -s -m 2 "http://127.0.0.1:$port/api/ps" | python3 -c \
      "import sys,json; m=json.load(sys.stdin)['models']; print(', '.join(x['name'] for x in m) or 'up, no model loaded')" \
      2>/dev/null || echo "down"
  done
}

stop() {
  for idx in "${!devices[@]}"; do
    port=$((BASE_PORT + idx))
    for p in $(pgrep -f "ollama serve"); do
      tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "OLLAMA_HOST=127.0.0.1:$port" && kill "$p" && echo "Worker $idx: stopped"
    done
  done
}

hosts() {
  local out=()
  for idx in "${!devices[@]}"; do
    port=$((BASE_PORT + idx))
    curl -s -m 2 "http://127.0.0.1:$port/api/version" >/dev/null && out+=("http://127.0.0.1:$port")
  done
  (IFS=,; echo "${out[*]}")
}

"$@"
