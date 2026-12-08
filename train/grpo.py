"""GRPO on top of the SFT model, with rule-based rewards only (no human or model judge).

For each prompt the model writes a group of poems; each poem is scored by the rewards below and
pushed up or down relative to its group's mean. A KL term (beta) keeps the policy near the SFT model.

Rewards (summed with the weights in REWARD_WEIGHTS):
  form    1 if the line count fits the requested form (any reasonable length for topic-only prompts)
  rhyme   share of required rhyme pairs that rhyme (rhymed forms only, else 0)
  repeat  penalty for repeated 4-grams and repeated lines
  finish  -1 if the poem is empty or was cut off at the length limit (did not end with EOS)
  topic   1 if the topic word appears in the poem (small weight; guards against drifting off topic)

Usage: accelerate launch --num_processes 8 train/grpo.py --model runs/sft_1.4b --data data/sft --out runs/grpo_1.4b
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "distill"))
sys.path.insert(0, str(ROOT / "train"))
from poem_checks import has_repeated_lines, line_count_ok, lines, mentions_topic, repeat4, rhyme_score  # noqa: E402
from templates import FORM_TEMPLATES, TOPIC_TEMPLATES, render  # noqa: E402

SEP = "\n\n"
REWARD_WEIGHTS = {"form": 1.0, "rhyme": 1.0, "repeat": 1.0, "finish": 1.0, "topic": 0.3}


def build_dataset(data_dir, n, seed):
    rng = random.Random(seed)
    pairs = sorted({(r["topic"], r["form"]) for r in map(json.loads, open(Path(data_dir) / "train.jsonl"))})
    form_t = [t for t in FORM_TEMPLATES if t[1] == "train"]
    topic_t = [t for t in TOPIC_TEMPLATES if t[1] == "train"]
    rows = []
    for topic, form in rng.sample(pairs, min(n, len(pairs))):
        if rng.random() < 0.7:   # most prompts name a form, so the form/rhyme rewards apply
            tid = rng.choices(form_t, weights=[t[2] for t in form_t])[0][0]
            rows.append({"prompt": render(tid, topic, form) + SEP, "topic": topic, "form": form})
        else:
            tid = rng.choices(topic_t, weights=[t[2] for t in topic_t])[0][0]
            rows.append({"prompt": render(tid, topic, form) + SEP, "topic": topic, "form": ""})
    return Dataset.from_list(rows)


def make_rewards(eos_id, max_len):
    def form(completions, form, **_):
        return [float(line_count_ok(f or None, len(lines(c)))) for c, f in zip(completions, form)]

    def rhyme(completions, form, **_):
        return [(rhyme_score(f, c) or 0.0) if f else 0.0 for c, f in zip(completions, form)]

    def repeat(completions, **_):
        return [-min(1.0, 5 * repeat4(c)) - (1.0 if has_repeated_lines(c) else 0.0) for c in completions]

    def finish(completions, completion_ids, **_):
        out = []
        for c, ids in zip(completions, completion_ids):
            cut = len(ids) >= max_len and (not ids or ids[-1] != eos_id)
            out.append(-1.0 if (not c.strip() or cut) else 0.0)
        return out

    def topic(completions, topic, **_):
        return [float(mentions_topic(t, c)) for c, t in zip(completions, topic)]

    return [form, rhyme, repeat, finish, topic]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_prompts", type=int, default=20000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--per_device_bs", type=int, default=8)
    ap.add_argument("--max_completion_length", type=int, default=256)
    ap.add_argument("--save_steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)

    cfg = GRPOConfig(
        output_dir=a.out, learning_rate=a.lr, max_steps=a.max_steps, per_device_train_batch_size=a.per_device_bs,
        gradient_accumulation_steps=1, num_generations=a.num_generations,
        max_completion_length=a.max_completion_length, temperature=0.9, top_p=0.95, beta=a.beta,
        reward_weights=list(REWARD_WEIGHTS.values()), lr_scheduler_type="constant_with_warmup", warmup_steps=20,
        bf16=True, logging_steps=10, save_steps=a.save_steps, save_total_limit=2, report_to=[], seed=a.seed,
        gradient_checkpointing=True,
    )
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok,
                          reward_funcs=make_rewards(tok.eos_token_id, a.max_completion_length),
                          train_dataset=build_dataset(a.data, a.n_prompts, a.seed))
    trainer.train()
    if trainer.is_world_process_zero():
        trainer.save_model(a.out)
        tok.save_pretrained(a.out)
        Path(a.out, "grpo_summary.json").write_text(json.dumps(
            {"model": a.model, "reward_weights": REWARD_WEIGHTS, "beta": a.beta, "lr": a.lr,
             "max_steps": a.max_steps, "log": trainer.state.log_history}, indent=1))


if __name__ == "__main__":
    main()
