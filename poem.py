"""Write poems with the trained models.

Examples (conda env nectar):
  python poem.py --topic love                                # GRPO 1.4B, topic only
  python poem.py --topic winter --form haiku -n 3            # 3 haiku
  python poem.py --topic fox --models base sft grpo          # compare models on the same prompt
  python poem.py --prompt "Could you write me a poem about rain?"   # your own phrasing
  python poem.py -i                                          # interactive: type a topic, get a poem

Models: base (Pythia-1.4B, untrained), sft410 (SFT 410M), sft (SFT 1.4B), grpo (GRPO 1.4B), or any path.
Forms: free_verse, haiku, rhymed_quatrains, couplets, sonnet.
"""
import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "distill"))
from templates import render  # noqa: E402

MODELS = {"base": "EleutherAI/pythia-1.4b", "sft410": str(ROOT / "runs/sft_410m"),
          "sft": str(ROOT / "runs/sft_1.4b"), "grpo": str(ROOT / "runs/grpo_1.4b")}
FORMS = ["free_verse", "haiku", "rhymed_quatrains", "couplets", "sonnet"]
_cache = {}


def load(name):
    path = MODELS.get(name, name)
    if path not in _cache:
        tok = AutoTokenizer.from_pretrained(path)
        tok.pad_token = tok.pad_token or tok.eos_token
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
        _cache[path] = (tok, model)
    return _cache[path]


def build_prompt(topic, form, prompt):
    if prompt:
        return prompt.strip() + "\n\n"
    return render("f1" if form else "t1", topic, form or "free_verse") + "\n\n"


@torch.no_grad()
def write(name, text, n, temperature, top_p, max_new, rep_penalty, seed):
    tok, model = load(name)
    if seed is not None:
        torch.manual_seed(seed)
    enc = tok([text] * n, return_tensors="pt").to(model.device)
    out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p, max_new_tokens=max_new,
                         repetition_penalty=rep_penalty, pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id)
    poems = []
    for row in out[:, enc["input_ids"].shape[1]:]:
        ids = row.tolist()
        ended = tok.eos_token_id in ids
        ids = ids[: ids.index(tok.eos_token_id)] if ended else ids
        poems.append(tok.decode(ids, skip_special_tokens=True).strip() + ("" if ended else "\n[... cut off]"))
    return poems


def run(a, topic, form, prompt):
    text = build_prompt(topic, form, prompt)
    print(f"\nPrompt: {text.strip()!r}")
    for name in a.models:
        for i, p in enumerate(write(name, text, a.n, a.temperature, a.top_p, a.max_new, a.rep_penalty, a.seed)):
            print(f"\n----- {name}" + (f" #{i + 1}" if a.n > 1 else "") + " -----\n" + p)
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic")
    ap.add_argument("--form", choices=FORMS)
    ap.add_argument("--prompt", help="use this exact text as the prompt instead of a template")
    ap.add_argument("--models", nargs="+", default=["grpo"])
    ap.add_argument("-n", type=int, default=1, help="poems per model")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--rep_penalty", type=float, default=1.0, help="1.0 = off")
    ap.add_argument("--seed", type=int)
    ap.add_argument("-i", "--interactive", action="store_true")
    a = ap.parse_args()

    if a.interactive:
        print("Type a topic, optionally followed by a form (e.g. 'winter haiku'). Empty line to quit.")
        while (line := input("topic> ").strip()):
            parts = line.split()
            form = parts[-1] if len(parts) > 1 and parts[-1] in FORMS else None
            run(a, " ".join(parts[:-1]) if form else line, form, None)
    elif a.topic or a.prompt:
        run(a, a.topic, a.form, a.prompt)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
