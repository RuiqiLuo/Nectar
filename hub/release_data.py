"""Package the Nectar poem data as a Hugging Face dataset and (optionally) upload it.

  python hub/release_data.py            # build hub/build/Nectar-Poems
  python hub/release_data.py --upload   # build, create the public dataset repo, upload
Configs: default (filtered train/validation/test), raw (all teacher poems + drop reason), topics.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from filter_data import reason_to_drop  # noqa: E402

OUT = ROOT / "hub/build/Nectar-Poems"
REPO = "RuiqiLuo/Nectar-Poems"
COLS = ["id", "topic", "category", "topic_split", "form", "tone", "poem"]


def clean(df):
    df = df.copy()
    df["category"] = df["category"].str.removeprefix("noun.")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data").mkdir(parents=True)

    # default: exactly the splits used in training
    for src, split in [("train", "train"), ("val", "validation"), ("eval", "test")]:
        df = clean(pd.read_json(ROOT / f"data/sft/{src}.jsonl", lines=True)[COLS])
        df.to_parquet(OUT / f"data/{split}.parquet", index=False)
        print(split, len(df))

    # raw: every teacher poem, with the filter's verdict (same order and rules as filter_data.py)
    rows, seen = [json.loads(l) for l in open(ROOT / "distill/poems/poems.jsonl")], set()
    for r in rows:
        r["drop_reason"] = reason_to_drop(r, seen, 0.15)
        r["kept"] = r["drop_reason"] is None
        r["poem"] = r.get("poem", "").strip()
    raw = clean(pd.DataFrame(rows)[COLS + ["kept", "drop_reason", "done_reason"]])
    raw.to_parquet(OUT / "data/raw.parquet", index=False)
    print("raw", len(raw), "kept", int(raw["kept"].sum()))

    topics = pd.read_csv(ROOT / "distill/topics.csv")[["topic", "category", "split"]]
    clean(topics).to_parquet(OUT / "data/topics.parquet", index=False)
    print("topics", len(topics))

    shutil.copy(ROOT / "hub/cards/Nectar-Poems.md", OUT / "README.md")
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(REPO, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=OUT, commit_message="Upload Nectar poems")
        print("uploaded https://huggingface.co/datasets/" + REPO)


if __name__ == "__main__":
    main()
