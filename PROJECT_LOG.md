# Nectar: Poem Distillation — Project Log

Last updated: 2026-12-08

## Background

In Stage 2 (topic → poem SFT on GPT-2 XL and Pythia 1B), the topic barely changed the output. With the same random seed, the model wrote almost the same first line before and after training. The cause is the training data: there were few topic–poem pairs, and they were noisy. So this stage builds new training data by distillation.

## Decided

- **Models.** Pythia-1.4B is the main model. Pythia-410M is used for fast iteration. GPT-2 XL is the control (it already has Stage 2 results).
- **Training.** Start from the base Pythia model and fine-tune (SFT) directly on the distilled data. There is no Stage 1 poem-continuation step.
- **Distillation.** The teacher model writes the poems; the student is fine-tuned on them. Teacher: `qwen3.8:27b` (thinking off). Judge: `gpt-oss:120b`.
- **Fresh start.** No earlier poem datasets or labels are reused.

## Topic data

Topics come from WordNet noun categories, and each chosen category is kept whole: no hand-picking and no frequency threshold. A word belongs to the category of its most frequent sense. The only cleaning removes entries that are not single lowercase words, plural forms, and words WordNet marks as offensive.

WordNet has 26 noun categories (40,771 words after cleaning). The 9 used for training are marked ✅.

| Category | Words | | Category | Words |
|---|---:|---|---|---:|
| person | 6,021 | | ✅ body | 1,024 |
| artifact | 5,892 | | quantity | 843 |
| act | 3,602 | | group | 748 |
| state | 2,896 | | event | 739 |
| attribute | 2,763 | | process | 623 |
| communication | 2,699 | | ✅ object (natural objects) | 549 |
| ✅ animal | 2,408 | | ✅ feeling | 492 |
| ✅ plant | 2,332 | | ✅ location | 489 |
| substance | 2,222 | | possession | 387 |
| cognition | 1,735 | | ✅ time | 380 |
| ✅ food | 1,046 | | ✅ phenomenon | 314 |
| | | | relation / shape / motive / Tops | 250 / 246 / 38 / 33 |

The 9 categories give **9,034 topics**. 15% of each category is held out for evaluation, which leaves 7,679 train and 1,355 held-out topics.

## Poem generation

**Tasks.** Each topic gets 6 poems: 2 free verse, plus 1 each of haiku, rhymed quatrains, couplets and sonnet. That makes **54,204 tasks**. Each task also gets a random tone (tender, playful, bitter, quiet, eerie, hopeful, angry or nostalgic). Only the teacher sees the tone.

**Teacher prompt.** The teacher gets the topic, a form specification and the tone. Rules:
- the poem must be about the topic and follow the form;
- avoid a short list of clichés;
- no title, no commentary;
- output the poem only.

**Pilot (315 poems, 7 per category × form).** Run at 2026-12-08 with 0 errors.

| Form | Off-spec |
|---|---|
| Rhymed quatrains | 0/63 |
| Sonnet | 1/63 |
| Haiku | 2/63 |
| Couplets | 2/63 |
| Free verse | 36/63 longer than 20 lines (median 21) |

- No titles were added.
- Clichés were almost absent.
- Overall quality is good.
- Known issues: rare words are sometimes misread (*alp* was written as a goat), and sonnet rhyme and meter are loose.
- Decision: keep the prompt as it is and filter afterwards instead of regenerating.

**Full run.** Started 2026-12-08.
- Setup: 8 × A6000, one Ollama server per GPU.
- Speed: about 6,200 poems/hour, so about 9 hours in total.
- Raising concurrency per GPU from 8 to 16 gave no speed-up. The Ollama log shows `n_seq_max = 1`, which suggests requests may not be batched.
- The run is resumable: rerunning skips finished tasks.

## Student input (phrasing templates)

At training time, each poem is paired with one of **13 training phrasings**:
- `Topic: X\nPoem:` (the Stage 2 format), about 30%;
- the bare topic word, about 20%;
- 11 other phrasings, e.g. `Write a poem about X.`, sharing the remaining 50%.

**3 more phrasings are held out** and used only at test time. The phrasing is re-sampled every epoch, so it adds variety without extra generation.

## Training pipeline (queued, runs automatically after generation)

`train/pipeline.sh` was launched on 2026-12-08. It waits until generation has finished and Ollama has stopped, then runs these steps in order. It stops at the first failed gate.

1. **Retry.** Regenerate any poems that failed.
2. **Filter** (`train/filter_data.py`, rules only). A poem is removed if it:
   - did not finish;
   - has a title or commentary;
   - has the wrong line count for its form;
   - repeats a line;
   - has repeat4 above 0.15;
   - is a duplicate.

   Splits are made by topic: held-out topics → `eval`, 2% of training topics → `val`, the rest → `train`. In the smoke test on 2,961 poems, 96% were kept.
3. **SFT Pythia-410M, then Pythia-1.4B** (`train/sft.py`, 8 GPUs).
   - Training: 2 epochs; learning rate 3e-5 (410M) / 2e-5 (1.4B); cosine schedule with 3% warmup; global batch size 64; max length 384.
   - Precision: fp32 master weights with bf16 autocast.
   - Loss: on the poem and EOS only.
   - Phrasing: re-sampled every time an example is read. Half the examples use topic-only phrasings and half use form phrasings (e.g. `Write a haiku about X.`).
   - Gate: validation loss must go down.
4. **Evaluate** (`train/evaluate.py`) the base 1.4B model and both SFT models. Three tests:
   - held-out topics;
   - words from categories not used in training;
   - the same-seed diagnostic (does the topic change the poem?).

   Metrics: EOS rate, empty rate, repeat4, topic mention, form line-count compliance, rhyme score.
5. **GRPO on the 1.4B SFT model** (`train/grpo.py`, TRL).
   - Settings: 1,000 steps; 8 generations per prompt; KL β = 0.04; learning rate 1e-6.
   - Rewards (rule-based only): form + rhyme + repetition penalty + finished-with-EOS + topic mention (weight 0.3).
   - Gate before GRPO: the SFT model's EOS rate on held-out topics must be ≥ 0.5 and its empty rate ≤ 0.2.
6. **Evaluate GRPO** and write `runs/summary.md`.

Log file: `logs/pipeline.log`. Model outputs go to `runs/`; data goes to `data/sft/`.

## Evaluation (planned)

- Held-out topics from the 9 training categories.
- Common words from categories not used in training, e.g. *mother*, *house*, *music*.
- The 3 held-out phrasings.

## Files (`distill/`)

| File | Purpose |
|---|---|
| `wordnet_topics.py` | builds `wordnet_candidates.csv` (all 26 categories) and `topics.csv` (chosen categories) |
| `build_tasks.py` | builds `tasks.jsonl` (54,204 tasks) and `tasks_pilot.jsonl` (315 tasks) |
| `generate.py` | sends tasks to the Ollama servers; writes `poems/poems.jsonl` (resumable) |
| `ollama_pool.sh` | starts, stops and checks the 8 Ollama servers (`start` / `stop` / `status` / `hosts`) |
| `templates.py` | the student phrasing templates |
| `pilot/` | pilot poems (`poems.jsonl`, and `poems_readable.md` for reading) |

Environment: conda env `nectar`.

## Open

- Form-aware phrasings, e.g. `Write a haiku about X.`.
- Filtering rules, and judge scoring with `gpt-oss:120b`.
- Why Pythia 160M and 410M had a higher validation loss after full fine-tuning in Stage 1.
- Optional: compare starting from the Stage 1 checkpoint against starting from the base model.
