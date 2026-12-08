"""Rule-based filtering of teacher poems, and train / val / eval split.

Drops a poem if it:
  - did not finish normally, or is empty
  - has a title or commentary line, or non-English characters
  - breaks the line-count rule of its form (see poem_checks.line_count_ok)
  - repeats a line, or has repeat4 > --max_repeat4
  - is an exact duplicate of an earlier poem

Splits by topic: held-out topics -> eval.jsonl (never trained on); 2% of train topics -> val.jsonl
(for validation loss); the rest -> train.jsonl.

Usage: python train/filter_data.py --poems distill/poems/poems.jsonl --out data/sft
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poem_checks import has_repeated_lines, line_count_ok, lines, repeat4  # noqa: E402

TITLE = re.compile(r"^(#|\*\*|title\b|here is|here's|sure\b|certainly)", re.I)
NON_ENGLISH = re.compile(r"[^\x00-\x7F’‘“”—–…éèêàçñüöä]")


def reason_to_drop(r, seen, max_repeat4):
    poem = r.get("poem", "").strip()
    if r.get("done_reason") != "stop" or not poem:
        return "unfinished_or_empty"
    ls = lines(poem)
    if TITLE.match(ls[0]) or ls[-1].startswith(("(", "Note")):
        return "title_or_commentary"
    if NON_ENGLISH.search(poem):
        return "non_english"
    if not line_count_ok(r["form"], len(ls)):
        return "line_count"
    if has_repeated_lines(poem):
        return "repeated_line"
    if repeat4(poem) > max_repeat4:
        return "repeat4"
    key = re.sub(r"\W+", " ", poem.lower()).strip()
    if key in seen:
        return "duplicate"
    seen.add(key)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_repeat4", type=float, default=0.15)
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.poems)]
    seen, kept, dropped = set(), [], Counter()
    for r in rows:
        why = reason_to_drop(r, seen, a.max_repeat4)
        if why:
            dropped[(r["form"], why)] += 1
        else:
            kept.append({k: r[k] for k in ("id", "topic", "category", "topic_split", "form", "tone")}
                        | {"poem": r["poem"].strip()})

    train_topics = sorted({r["topic"] for r in kept if r["topic_split"] == "train"})
    rng = random.Random(a.seed)
    val_topics = set(rng.sample(train_topics, max(1, round(len(train_topics) * a.val_frac))))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "val": [], "eval": []}
    for r in kept:
        s = "eval" if r["topic_split"] == "heldout" else ("val" if r["topic"] in val_topics else "train")
        splits[s].append(r)
    for s, rs in splits.items():
        with (out / f"{s}.jsonl").open("w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {"input": len(rows), "kept": len(kept), **{s: len(rs) for s, rs in splits.items()},
             "kept_by_form": dict(Counter(r["form"] for r in kept)),
             "dropped": {f"{f}/{w}": n for (f, w), n in sorted(dropped.items())}}
    (out / "filter_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
