"""Generate poems with a (fine-tuned or base) model and compute rule-based metrics.

Prompt sets (all built deterministically, identical for every model):
  heldout_topics   held-out topics from the 9 training categories; each gets the canonical prompt,
                   a form prompt and one held-out (never-trained) phrasing
  other_categories common words from WordNet categories not used in training (mother, house, ...)
  same_seed        the Stage 2 diagnostic: 20 topics generated with the same random seed; a model
                   that ignores the topic writes the same first line for all of them

Metrics: EOS rate, empty rate, repeat4, topic mention rate, line-count compliance and rhyme score
(form prompts), distinct first lines (same_seed).

Usage: python train/evaluate.py --model runs/sft_1.4b --data data/sft --out runs/sft_1.4b/eval
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "distill"))
sys.path.insert(0, str(ROOT / "train"))
from poem_checks import FORMS, line_count_ok, lines, mentions_topic, repeat4, rhyme_score  # noqa: E402
from templates import heldout_template_ids, is_form_template, render  # noqa: E402

SEP = "\n\n"
# Common words from categories NOT used in training (person, artifact, communication, state, cognition, group).
OTHER_CATEGORY_WORDS = ["mother", "father", "friend", "child", "stranger", "soldier", "teacher", "house",
                        "window", "door", "key", "bridge", "ship", "clock", "music", "song", "letter",
                        "story", "language", "peace", "freedom", "silence", "memory", "dream", "faith",
                        "idea", "family", "crowd", "war", "journey"]


def build_prompts(data_dir, topics_per_category, seed):
    rng = random.Random(seed)
    eval_rows = [json.loads(l) for l in open(Path(data_dir) / "eval.jsonl")]
    by_cat = defaultdict(set)
    for r in eval_rows:
        by_cat[r["category"]].add(r["topic"])
    trained = {json.loads(l)["topic"] for l in open(Path(data_dir) / "train.jsonl")}
    held_t = heldout_template_ids()
    prompts = []
    for cat in sorted(by_cat):
        for i, topic in enumerate(rng.sample(sorted(by_cat[cat]), min(topics_per_category, len(by_cat[cat])))):
            form = rng.choice(FORMS)
            for tid in ("t1", "f1", held_t[i % len(held_t)]):
                prompts.append({"set": "heldout_topics", "topic": topic, "category": cat, "template": tid,
                                "form": form if is_form_template(tid) else None})
    for topic in OTHER_CATEGORY_WORDS:
        if topic in trained:
            continue
        form = rng.choice(FORMS)
        for tid in ("t1", "f1"):
            prompts.append({"set": "other_categories", "topic": topic, "category": "other", "template": tid,
                            "form": form if is_form_template(tid) else None})
    for p in prompts:
        p["prompt"] = render(p["template"], p["topic"], p["form"] or "free_verse") + SEP
    same_seed = sorted({p["topic"] for p in prompts if p["set"] == "heldout_topics"})
    same_seed = rng.sample(same_seed, min(20, len(same_seed)))
    return prompts, same_seed


@torch.no_grad()
def generate(model, tok, texts, max_new, bs, seed=None):
    outs = []
    for i in range(0, len(texts), bs):
        if seed is not None:
            torch.manual_seed(seed)
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.1,
                             max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            ids = row.tolist()
            eos = tok.eos_token_id in ids
            ids = ids[: ids.index(tok.eos_token_id)] if eos else ids
            outs.append((tok.decode(ids, skip_special_tokens=True).strip(), eos))
    return outs


def summarize(rows):
    m = {"n": len(rows),
         "eos_rate": sum(r["eos"] for r in rows) / len(rows),
         "empty_rate": sum(not r["poem"] for r in rows) / len(rows),
         "repeat4": sum(repeat4(r["poem"]) for r in rows) / len(rows),
         "mentions_topic": sum(mentions_topic(r["topic"], r["poem"]) for r in rows) / len(rows),
         "mean_lines": sum(len(lines(r["poem"])) for r in rows) / len(rows)}
    fr = [r for r in rows if r["form"]]
    if fr:
        m["form_line_count_ok"] = sum(line_count_ok(r["form"], len(lines(r["poem"]))) for r in fr) / len(fr)
        rs = [s for r in fr if (s := rhyme_score(r["form"], r["poem"])) is not None]
        m["rhyme_score"] = sum(rs) / len(rs) if rs else None
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topics_per_category", type=int, default=15)
    ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()

    prompts, same_seed_topics = build_prompts(a.data, a.topics_per_category, a.seed)
    torch.manual_seed(a.seed)
    gens = generate(model, tok, [p["prompt"] for p in prompts], a.max_new, a.bs)
    rows = [p | {"poem": g, "eos": e} for p, (g, e) in zip(prompts, gens)]

    # same-seed diagnostic: one prompt per call, identical seed for each topic
    ss_prompts = [render("t1", t, "free_verse") + SEP for t in same_seed_topics]
    ss = [generate(model, tok, [p], a.max_new, 1, seed=1234)[0] for p in ss_prompts]
    first = [(lines(g)[0].lower() if lines(g) else "") for g, _ in ss]

    metrics = {"model": a.model}
    for s in ("heldout_topics", "other_categories"):
        metrics[s] = summarize([r for r in rows if r["set"] == s])
    held_ids = set(heldout_template_ids())
    metrics["heldout_phrasings"] = summarize([r for r in rows if r["template"] in held_ids])
    metrics["same_seed"] = {"n_topics": len(first), "distinct_first_lines": len(set(first)) / max(1, len(first))}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "samples.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for t, (g, e) in zip(same_seed_topics, ss):
            f.write(json.dumps({"set": "same_seed", "topic": t, "poem": g, "eos": e}, ensure_ascii=False) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    with (out / "samples.md").open("w") as f:
        f.write(f"# Samples: {a.model}\n\n")
        pick = random.Random(1).sample(rows, min(60, len(rows)))
        for r in sorted(pick, key=lambda r: (r["set"], r["topic"])):
            f.write(f"### {r['topic']} ({r['set']}, {r['template']}, form={r['form']})\n\n"
                    f"Prompt: `{r['prompt'].strip()!r}`\n\n```\n{r['poem']}\n```\n\n")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
