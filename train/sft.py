"""Supervised fine-tuning of a base causal LM on the filtered teacher poems.

Each example = phrasing template (sampled anew every time the example is read) + blank line + poem + EOS.
The loss covers only the poem and EOS, not the prompt.

Usage (single GPU or torchrun for several):
  torchrun --nproc_per_node 8 train/sft.py --model EleutherAI/pythia-1.4b --data data/sft --out runs/sft_1.4b --lr 2e-5
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "distill"))
from templates import render, sample_train_template  # noqa: E402

SEP = "\n\n"


class PoemDataset(Dataset):
    def __init__(self, path, tok, max_len, fixed_template=None, seed=0):
        self.rows = [json.loads(l) for l in open(path)]
        self.tok, self.max_len, self.fixed, self.seed = tok, max_len, fixed_template, seed
        self.calls = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if self.fixed:                      # validation: a fixed phrasing so the loss is comparable
            tid = self.fixed
        else:                               # training: new phrasing each time the example is read
            self.calls += 1
            tid = sample_train_template(random.Random(hash((self.seed, i, self.calls))))
        prompt = render(tid, r["topic"], r["form"]) + SEP
        p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        y_ids = self.tok(r["poem"], add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
        ids = (p_ids + y_ids)[: self.max_len]
        labels = ([-100] * len(p_ids) + y_ids)[: self.max_len]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--per_device_bs", type=int, default=8)
    ap.add_argument("--global_bs", type=int, default=64)
    ap.add_argument("--max_steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # fp32 master weights; bf16=True below gives bf16 autocast for compute
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)

    train = PoemDataset(Path(a.data) / "train.jsonl", tok, a.max_len, seed=a.seed)
    val = PoemDataset(Path(a.data) / "val.jsonl", tok, a.max_len, fixed_template="t1")
    world = int(__import__("os").environ.get("WORLD_SIZE", 1))
    accum = max(1, a.global_bs // (a.per_device_bs * world))

    args = TrainingArguments(
        output_dir=a.out, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.per_device_bs, per_device_eval_batch_size=a.per_device_bs,
        gradient_accumulation_steps=accum, lr_scheduler_type="cosine", warmup_steps=0.03,
        weight_decay=0.0, bf16=True, logging_steps=10, eval_strategy="epoch" if a.max_steps < 0 else "no",
        save_strategy="no", report_to=[], dataloader_num_workers=2, remove_unused_columns=False,
        gradient_checkpointing=a.grad_ckpt, ddp_find_unused_parameters=False, seed=a.seed,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=lambda b: collate(b, tok.pad_token_id))

    before = trainer.evaluate()["eval_loss"]
    trainer.train()
    after = trainer.evaluate()["eval_loss"]
    if trainer.is_world_process_zero():
        trainer.save_model(a.out)
        tok.save_pretrained(a.out)
        summary = {"model": a.model, "val_loss_before": before, "val_loss_after": after,
                   "train_examples": len(train), "global_bs": a.per_device_bs * world * accum, "lr": a.lr,
                   "epochs": a.epochs, "log": trainer.state.log_history}
        Path(a.out, "sft_summary.json").write_text(json.dumps(summary, indent=1))
        print(f"val loss {before:.4f} -> {after:.4f}")
        ok = math.isfinite(after) and after < before
        Path(a.out, "GATE_OK" if ok else "GATE_FAIL").touch()


if __name__ == "__main__":
    main()
