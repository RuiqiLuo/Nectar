"""Turn topics.csv into poem-writing tasks for the teacher.

Each topic gets one task per form, and two for free verse (6 tasks per topic). Each task also gets a
random tone. The teacher sees topic + form + tone; the student's phrasing templates are attached
later, when the training set is built (see templates.py).

Outputs (in distill/):
  tasks.jsonl         every task: {"id", "topic", "category", "topic_split", "form", "tone"}
  tasks_pilot.jsonl   a pilot sample, balanced over category x form (--pilot_per_cell tasks per cell)

Usage (conda env nectar):
  python distill/build_tasks.py
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent

# form -> number of poems per topic
FORMS = {"free_verse": 2, "haiku": 1, "rhymed_quatrains": 1, "couplets": 1, "sonnet": 1}
TONES = ["tender", "playful", "bitter", "quiet", "eerie", "hopeful", "angry", "nostalgic"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot_per_cell", type=int, default=7, help="pilot tasks per (category, form) cell")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    tasks = []
    for r in csv.DictReader((OUT / "topics.csv").open()):
        for form, n in FORMS.items():
            for k in range(n):
                tasks.append({"id": f"{r['topic']}|{form}|{k}", "topic": r["topic"], "category": r["category"],
                              "topic_split": r["split"], "form": form, "tone": rng.choice(TONES)})

    with (OUT / "tasks.jsonl").open("w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")

    cells = defaultdict(list)
    for t in tasks:
        cells[(t["category"], t["form"])].append(t)
    pilot = [t for key in sorted(cells) for t in rng.sample(cells[key], a.pilot_per_cell)]
    with (OUT / "tasks_pilot.jsonl").open("w") as f:
        for t in pilot:
            f.write(json.dumps(t) + "\n")

    print(f"tasks: {len(tasks)}  topics: {len(tasks) // sum(FORMS.values())}")
    print("by form:", dict(Counter(t["form"] for t in tasks)))
    print(f"pilot: {len(pilot)} ({len(cells)} cells x {a.pilot_per_cell})")


if __name__ == "__main__":
    main()
