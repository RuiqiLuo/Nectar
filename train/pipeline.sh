#!/bin/bash
# Full pipeline after teacher generation: filter -> SFT 410M -> SFT 1.4B -> eval -> GRPO 1.4B -> eval -> summary.
# Each stage writes a GATE_OK / GATE_FAIL marker or metrics; the pipeline stops at the first failure.
#   setsid nohup bash train/pipeline.sh > logs/pipeline.log 2>&1 < /dev/null &
set -eo pipefail
cd /data/ruiqi/project/Nectar
source /data/ruiqi/miniconda3/etc/profile.d/conda.sh
conda activate nectar
set -u   # after conda activate, whose scripts use unset variables
export TOKENIZERS_PARALLELISM=false
log() { echo "[$(date '+%F %T')] $*"; }

# 1. wait until teacher generation has finished and Ollama has been stopped (stop_after_generate.sh)
log "waiting for generation to finish"
until grep -q "generate.py exited" distill/logs/stop_after_generate.log 2>/dev/null; do sleep 300; done
sleep 60
N_TASKS=$(wc -l < distill/tasks.jsonl)
N_POEMS=$(wc -l < distill/poems/poems.jsonl)
if [ "$N_POEMS" -lt "$N_TASKS" ]; then   # some requests failed: retry them once
  log "only $N_POEMS / $N_TASKS poems; retrying missing tasks"
  bash distill/ollama_pool.sh start
  python -u distill/generate.py --tasks distill/tasks.jsonl --out distill/poems/poems.jsonl \
    --hosts "$(bash distill/ollama_pool.sh hosts)" --per_host 16
  bash distill/ollama_pool.sh stop
  sleep 30
fi
log "poems: $(wc -l < distill/poems/poems.jsonl) / $N_TASKS"

# 2. filter + split
python train/filter_data.py --poems distill/poems/poems.jsonl --out data/sft

gate() { [ -f "$1/GATE_OK" ] || { log "GATE FAILED: $1"; exit 1; }; }
TRAIN_PROCESSES=${NECTAR_TRAIN_PROCESSES:-$(python -c 'import torch; print(max(1, torch.cuda.device_count()))')}

# 3. SFT Pythia-410M (fast check)
log "SFT 410M"
torchrun --nproc_per_node "$TRAIN_PROCESSES" --master_port 29621 train/sft.py --model EleutherAI/pythia-410m \
  --data data/sft --out runs/sft_410m --lr 3e-5 --epochs 2 --per_device_bs 8 --global_bs 64
gate runs/sft_410m
python train/evaluate.py --model runs/sft_410m --data data/sft --out runs/sft_410m/eval

# 4. SFT Pythia-1.4B
log "SFT 1.4B"
torchrun --nproc_per_node "$TRAIN_PROCESSES" --master_port 29622 train/sft.py --model EleutherAI/pythia-1.4b \
  --data data/sft --out runs/sft_1.4b --lr 2e-5 --epochs 2 --per_device_bs 8 --global_bs 64 --grad_ckpt
gate runs/sft_1.4b
python train/evaluate.py --model runs/sft_1.4b --data data/sft --out runs/sft_1.4b/eval
python train/evaluate.py --model EleutherAI/pythia-1.4b --data data/sft --out runs/base_1.4b/eval

# 5. gate before GRPO: the SFT model must mostly finish its poems and not output empty text
python - <<'EOF'
import json, sys
m = json.load(open("runs/sft_1.4b/eval/metrics.json"))["heldout_topics"]
ok = m["eos_rate"] >= 0.5 and m["empty_rate"] <= 0.2
print("GRPO gate:", "OK" if ok else "FAIL", m)
sys.exit(0 if ok else 1)
EOF

# 6. GRPO on the 1.4B SFT model
log "GRPO 1.4B"
accelerate launch --num_processes "$TRAIN_PROCESSES" --main_process_port 29623 train/grpo.py --model runs/sft_1.4b \
  --data data/sft --out runs/grpo_1.4b --max_steps 1000 --per_device_bs 8 --num_generations 8
python train/evaluate.py --model runs/grpo_1.4b --data data/sft --out runs/grpo_1.4b/eval

# 7. summary table
python - <<'EOF'
import json
from pathlib import Path
runs = ["base_1.4b", "sft_410m", "sft_1.4b", "grpo_1.4b"]
keys = ["eos_rate", "empty_rate", "repeat4", "mentions_topic", "form_line_count_ok", "rhyme_score", "mean_lines"]
out = ["# Results summary", ""]
for s in ["heldout_topics", "other_categories", "heldout_phrasings"]:
    out += [f"## {s}", "", "| run | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for r in runs:
        p = Path(f"runs/{r}/eval/metrics.json")
        if p.exists():
            m = json.load(open(p))[s]
            out.append(f"| {r} | " + " | ".join("-" if m.get(k) is None else f"{m[k]:.3f}" for k in keys) + " |")
    out.append("")
out += ["## same_seed (distinct first lines across 20 topics, same seed; 1.0 = topic changes the poem)", ""]
for r in runs:
    p = Path(f"runs/{r}/eval/metrics.json")
    if p.exists():
        out.append(f"- {r}: {json.load(open(p))['same_seed']['distinct_first_lines']:.2f}")
for r in ["sft_410m", "sft_1.4b"]:
    p = Path(f"runs/{r}/sft_summary.json")
    if p.exists():
        s = json.load(open(p))
        out.append(f"- {r} val loss: {s['val_loss_before']:.3f} -> {s['val_loss_after']:.3f}")
Path("runs/summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
EOF
log "pipeline finished"
