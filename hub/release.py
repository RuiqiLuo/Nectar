"""Export the trained models as fp16 Hugging Face repos and (optionally) upload them.

  python hub/release.py                # build hub/build/Nectar-1.4B and hub/build/Nectar-410M
  python hub/release.py --upload       # build, then create the public repos and upload
"""
import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parents[1]
HUB = ROOT / "hub"
USER = "RuiqiLuo"
RELEASES = {"Nectar-1.4B": ROOT / "runs/grpo_1.4b", "Nectar-410M": ROOT / "runs/sft_410m"}
EXTRA = ["nectar.py", "Nectar_demo.ipynb"]


def build(name, src):
    out = HUB / "build" / name
    if out.exists():
        shutil.rmtree(out)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32).half()
    model.generation_config = GenerationConfig(
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id,
        do_sample=True, temperature=0.8, top_p=0.9, max_new_tokens=320)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    shutil.copy(HUB / "cards" / f"{name}.md", out / "README.md")
    for f in EXTRA:
        shutil.copy(HUB / f, out / f)
    print(name, "->", out, f"{sum(p.stat().st_size for p in out.iterdir()) / 1e9:.2f} GB")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    for name, src in RELEASES.items():
        out = build(name, src)
        if a.upload:
            from huggingface_hub import HfApi
            api = HfApi()
            repo = f"{USER}/{name}"
            api.create_repo(repo, private=False, exist_ok=True)
            api.upload_folder(repo_id=repo, folder_path=out, commit_message="Upload Nectar model")
            print("uploaded https://huggingface.co/" + repo)


if __name__ == "__main__":
    main()
