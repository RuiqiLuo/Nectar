#!/bin/bash
# Wait for the generation process to exit, then stop the Ollama servers to free GPU memory.
#   distill/stop_after_generate.sh <generate.py pid>
cd /data/ruiqi/project/Nectar
while kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "$(date) generate.py exited; poems: $(wc -l < distill/poems/poems.jsonl) / $(wc -l < distill/tasks.jsonl)"
tail -1 distill/logs/full_gen.log
bash distill/ollama_pool.sh stop
sleep 10
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
