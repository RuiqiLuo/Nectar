"""Build the topic pool from WordNet: whole WordNet noun categories, every word kept.

A WordNet noun category is a lexicographer file (noun.animal, noun.feeling, ...). A word belongs to
the category of its most frequent noun sense. We choose categories and keep all their words; no
frequency threshold and no hand-picking of words.

The only cleaning is about whether an entry is a usable single-word noun at all:
  - single lowercase word (drops phrases, proper nouns, numbers)
  - not a plural/inflected form of another noun in WordNet ("years" -> "year")
  - not an offensive term (WordNet marks these in the gloss)

Outputs (in distill/):
  wordnet_candidates.csv   every cleaned word of every noun category, with its gloss
  topics.csv               the words of the chosen categories, with a train / heldout split

Usage (conda env nectar):
  python distill/wordnet_topics.py                                   # candidates only
  python distill/wordnet_topics.py --categories noun.animal noun.feeling
"""
import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

OUT = Path(__file__).resolve().parent
OFFENSIVE = re.compile(r"\b(offensive|derogatory|disparaging|slur|obscene|vulgar|contemptuous)\b", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="*", default=[], help="WordNet noun categories to keep whole")
    ap.add_argument("--heldout", type=float, default=0.15, help="fraction of each category held out for evaluation")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    words = {l.name() for s in wn.all_synsets("n") for l in s.lemmas()}
    rows, dropped = [], Counter()
    for w in sorted(words):
        if not re.fullmatch(r"[a-z]+", w):
            dropped["not_single_lowercase_word"] += 1
            continue
        if any(b != w and b in words for b in wn._morphy(w, wn.NOUN)):
            dropped["inflected"] += 1
            continue
        senses = wn.synsets(w, "n")
        if any(OFFENSIVE.search(s.definition()) for s in senses):
            dropped["offensive"] += 1
            continue
        rows.append({"topic": w, "category": senses[0].lexname(), "gloss": senses[0].definition()})

    rows.sort(key=lambda r: (r["category"], r["topic"]))
    with (OUT / "wordnet_candidates.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["topic", "category", "gloss"])
        wr.writeheader()
        wr.writerows(rows)

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["topic"])
    print("dropped:", dict(dropped))
    print(f"candidates: {len(rows)} in {len(by_cat)} categories")
    for cat, ws in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
        print(f"  {cat:20s} {len(ws):6d}")

    if a.categories:
        unknown = set(a.categories) - set(by_cat)
        assert not unknown, f"unknown categories: {unknown}"
        rng = random.Random(a.seed)
        selected = []
        for cat in a.categories:
            ws = by_cat[cat]
            held = set(rng.sample(ws, round(len(ws) * a.heldout)))
            # zipf is shown for reference only (not used to filter)
            selected += [{"topic": w, "category": cat, "zipf": zipf_frequency(w, "en"),
                          "split": "heldout" if w in held else "train"} for w in ws]
        with (OUT / "topics.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["topic", "category", "zipf", "split"])
            wr.writeheader()
            wr.writerows(selected)
        print(f"topics.csv: {len(selected)} words from {len(a.categories)} categories")


if __name__ == "__main__":
    main()
