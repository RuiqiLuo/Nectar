"""Generate the side-by-side showcase: same prompt, same seed, every model (+ the teacher).

Words: one per training category (two for time), plus "mother" from a category never trained on.
Prompts per word: topic only ("Topic: X\nPoem:") and one per form ("Topic: X\nForm: haiku\nPoem:").

Usage (conda env nectar; teacher needs an Ollama server, see --teacher_host):
  python showcase/generate_showcase.py --teacher_host http://127.0.0.1:37607
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "distill"))
from templates import render  # noqa: E402

WORDS = ["love", "childhood", "winter", "fox", "rose", "hand", "bread", "moon", "rain", "home", "mother"]
FORMS = [None, "free_verse", "haiku", "rhymed_quatrains", "couplets", "sonnet"]
MODELS = {"base": "EleutherAI/pythia-1.4b", "sft410": str(ROOT / "runs/sft_410m"),
          "sft": str(ROOT / "runs/sft_1.4b"), "grpo": str(ROOT / "runs/grpo_1.4b")}


@torch.no_grad()
def gen(model, tok, text, seed):
    torch.manual_seed(seed)
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.9, max_new_tokens=320,
                         pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    ids = out[0, enc["input_ids"].shape[1]:].tolist()
    ended = tok.eos_token_id in ids
    ids = ids[: ids.index(tok.eos_token_id)] if ended else ids
    return {"poem": tok.decode(ids, skip_special_tokens=True).strip(), "ended": ended}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_host")
    ap.add_argument("--out", default=str(ROOT / "showcase/showcase.json"))
    a = ap.parse_args()

    topics = {r["topic"]: r for r in csv.DictReader(open(ROOT / "distill/topics.csv"))}
    items = []
    for wi, w in enumerate(WORDS):
        t = topics.get(w)
        for fi, form in enumerate(FORMS):
            items.append({"word": w, "category": t["category"] if t else "not trained (noun.person)",
                          "split": t["split"] if t else "unseen category", "form": form or "topic only",
                          "prompt": render("f1" if form else "t1", w, form or "free_verse"),
                          "seed": 1000 + wi * 10 + fi, "_form": form, "outputs": {}})

    for name, path in MODELS.items():
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        for it in items:
            it["outputs"][name] = gen(model, tok, it["prompt"] + "\n\n", it["seed"])
        print("done", name, flush=True)
        del model
        torch.cuda.empty_cache()

    if a.teacher_host:
        from generate import ask  # distill/generate.py
        for it in items:
            task = {"topic": it["word"], "form": it["_form"] or "free_verse", "tone": "quiet"}
            r = ask(a.teacher_host, task, 0.9)
            it["outputs"]["teacher"] = {"poem": r["poem"], "ended": True}
        print("done teacher", flush=True)

    for it in items:
        it.pop("_form")
    Path(a.out).write_text(json.dumps(items, ensure_ascii=False, indent=1))
    print("wrote", a.out, len(items), "prompts")


if __name__ == "__main__":
    main()
