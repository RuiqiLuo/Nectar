"""Ask the teacher (Qwen via Ollama) to write one poem per task.

Requests are spread over several Ollama servers (one per GPU). Results are appended as they arrive,
so an interrupted run can be restarted: tasks whose id is already in the output file are skipped.

Usage (conda env nectar):
  python distill/generate.py --tasks distill/tasks_pilot.jsonl --out distill/pilot/poems.jsonl \
      --hosts $(bash distill/ollama_pool.sh hosts)
"""
import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import cycle
from pathlib import Path

MODEL = "qwen3.8:27b"

FORM_SPEC = {
    "free_verse": "free verse: no fixed rhyme or meter, varied line lengths, 8 to 20 lines",
    "haiku": "a haiku: exactly 3 lines of roughly 5, 7 and 5 syllables",
    "rhymed_quatrains": "rhymed quatrains: 2 to 4 stanzas of 4 lines each, rhyme scheme ABAB, true rhymes",
    "couplets": "rhyming couplets: 6 to 12 lines, each pair of lines rhymes (AABBCC...)",
    "sonnet": "a sonnet: 14 lines of roughly 10 syllables each, rhyme scheme ABAB CDCD EFEF GG",
}

SYSTEM = ("You are a skilled contemporary poet. You write original poems in plain, precise English. "
          "You prefer concrete images, specific nouns and verbs, and surprising but earned turns of thought. "
          "You never explain the poem.")

USER = """Write an original poem.

Topic: {topic}
Form: {form_spec}
Tone: {tone}

Rules:
- The poem must clearly be about the topic.
- Follow the form exactly.
- Avoid these overused words and phrases: whisper, tapestry, symphony, ethereal, embrace, echoes,
  velvet, dance of, soul, heart's desire, "in the silence", "a testament to".
- No title, no commentary, no quotation marks, no numbering.
- Output only the poem lines. Separate stanzas with one blank line."""


def ask(host, task, temperature):
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(topic=task["topic"], form_spec=FORM_SPEC[task["form"]],
                                                    tone=task["tone"])},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "top_p": 0.95, "num_predict": 600, "num_ctx": 2048},
    }
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read())
    return {**task, "poem": res["message"]["content"].strip(), "host": host,
            "gen_tokens": res.get("eval_count"), "gen_sec": round(res.get("eval_duration", 0) / 1e9, 2),
            "done_reason": res.get("done_reason")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hosts", required=True, help="comma-separated Ollama URLs")
    ap.add_argument("--per_host", type=int, default=8, help="concurrent requests per server")
    ap.add_argument("--temperature", type=float, default=0.9)
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    tasks = [t for t in map(json.loads, open(a.tasks)) if t["id"] not in done]
    hosts = a.hosts.split(",")
    print(f"{len(tasks)} tasks to do ({len(done)} already done), {len(hosts)} servers x {a.per_host}", flush=True)

    lock, n_ok, n_err, t0 = threading.Lock(), 0, 0, time.time()
    host_of = cycle(hosts)
    with ThreadPoolExecutor(len(hosts) * a.per_host) as ex, out.open("a") as f:
        futs = {ex.submit(ask, next(host_of), t, a.temperature): t for t in tasks}
        for fut in as_completed(futs):
            try:
                row = fut.result()
            except Exception as e:  # keep going; a rerun retries failed tasks
                n_err += 1
                print(f"ERROR {futs[fut]['id']}: {e}", flush=True)
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
                if n_ok % 25 == 0 or n_ok == len(tasks):
                    el = time.time() - t0
                    print(f"{n_ok}/{len(tasks)} done, {n_ok / el * 3600:.0f} poems/hour, errors {n_err}", flush=True)
    print(f"finished: {n_ok} ok, {n_err} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
