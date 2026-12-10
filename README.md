<p align="center"><img src="assets/logo.svg" alt="Nectar" width="420"></p>

<p align="center">
  <a href="https://huggingface.co/RuiqiLuo/Nectar-1.4B"><img src="https://img.shields.io/badge/Hugging%20Face-Nectar--1.4B-FFD21E?logo=huggingface&logoColor=FFD21E" alt="Nectar-1.4B on Hugging Face"></a>
  <a href="https://huggingface.co/RuiqiLuo/Nectar-410M"><img src="https://img.shields.io/badge/Hugging%20Face-Nectar--410M-FFD21E?logo=huggingface&logoColor=FFD21E" alt="Nectar-410M on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/RuiqiLuo/Nectar-Poems"><img src="https://img.shields.io/badge/Hugging%20Face-Nectar--Poems-FFD21E?logo=huggingface&logoColor=FFD21E" alt="Nectar-Poems dataset on Hugging Face"></a>
</p>

**Nectar** consists of two Pythia-based language models with 410 million and 1.4 billion parameters. Both write short poems in English from a topic you provide. You can also ask for a specific form, including free verse, haiku, quatrains, couplets, and sonnets.

## Why

In our earlier Stage 2 (topic → poem fine-tuning on about 700 tag-derived pairs), the topic barely changed the output: with the same random seed, a model wrote the same first line whatever the topic. The training pairs were too few and too noisy. Nectar builds a large, clean topic → poem dataset instead.

## Pipeline

```
WordNet categories ─► 9,034 topics ─► 54,204 writing tasks ─► teacher (Qwen 27B) ─► filter ─► SFT ─► GRPO
```

### 1. Topics from a dictionary

Topics come from **WordNet**, which sorts every English noun into one of 26 categories (animal, feeling, artifact, ...). A word belongs to the category of its most common meaning.

We kept **9 whole categories**, every word in them, with no hand-picking:

| Category | Words | Examples |
|---|---:|---|
| feeling | 492 | love, grief, joy |
| animal | 2,408 | fox, owl, raven |
| plant | 2,332 | rose, oak, moss |
| body | 1,024 | hand, eye, skin |
| food | 1,046 | bread, honey, wine |
| object | 549 | moon, sea, river |
| phenomenon | 314 | rain, snow, moonlight |
| time | 380 | winter, dawn, childhood |
| location | 489 | home, city, horizon |

The other categories (person, artifact, communication, ...) are dominated by generic or technical words, so we left them out of training. We use a few of their common words (*mother*, *house*, *music*) as a test of topics the model has never seen.

15% of each category is **held out** and never used for training.

### 2. Prompts

**Teacher.** Each topic gets **6 poems**: 2 free verse, plus 1 haiku, 1 in rhymed quatrains, 1 in rhyming couplets and 1 sonnet. The teacher sees:

- the topic;
- a precise form specification (e.g. *14 lines, ABAB CDCD EFEF GG*);
- a random tone (tender, playful, bitter, quiet, eerie, hopeful, angry, nostalgic).

It is told to stay on topic, to avoid a short list of clichés, and to output only the poem.

**Student.** The student sees one of **23 phrasings** (`distill/templates.py`):

| Kind | In training | Held out (test only) |
|---|---:|---:|
| Topic only, e.g. `Topic: fox` / `Poem:`, `Write a poem about fox.`, or just `Fox` | 13 | 3 |
| With form, e.g. `Write a haiku about fox.`, `Topic: fox` / `Form: sonnet` / `Poem:` | 6 | 1 |

The phrasing is re-drawn every time a poem is read, so each epoch pairs the same poem with new wording at no extra generation cost.

### 3. Data generation and filtering

The teacher is `qwen3.8:27b` (thinking off), served by Ollama. It wrote all 54,204 poems in about 8.5 hours with 0 errors.

A poem is dropped by rule-based filters (`train/filter_data.py`) if it:

- did not finish, or has a title or commentary;
- has the wrong line count for its form;
- repeats a line or has heavy word repetition;
- duplicates another poem.

**52,988 poems kept (98%).** They are split by topic: 44,109 train, 908 validation, and 7,971 held-out evaluation poems. The full data, including the dropped poems, is on Hugging Face as [Nectar-Poems](https://huggingface.co/datasets/RuiqiLuo/Nectar-Poems).

### 4. Training algorithms

| | Base (baseline) | SFT | GRPO |
|---|---|---|---|
| What it is | Pythia-1.4B as released | Supervised fine-tuning on the teacher's poems | Reinforcement learning on top of SFT |
| Learns from | — | Copying the teacher, token by token | Its own poems, scored by rules |
| Signal | — | Cross-entropy on the poem (prompt masked) | Reward relative to the other poems in its group |
| Needs labels? | — | Teacher poems | No: rewards are computed by code |
| Settings | — | 2 epochs, lr 2e-5 (410M: 3e-5), batch 64, cosine schedule, bf16 mixed precision | 1,000 steps, 8 poems per prompt, KL β = 0.04, lr 1e-6 |
| Training time | — | 5 min (410M), 13 min (1.4B) | 1 h 50 min |

**SFT** shows the model good poems and asks it to reproduce them. It learns whatever the data shows: topic, structure, style.

**GRPO** (Group Relative Policy Optimization) makes the model write 8 poems for one prompt and scores each with a reward. Poems that score above the group average become more likely; those below become less likely. No human ranking and no separate reward model are needed. Our reward adds up:

- correct line count for the form;
- share of rhymes that land;
- a penalty for repetition;
- a penalty for not finishing;
- a small bonus for naming the topic.

A KL term keeps the model close to the SFT model.

## Results (held-out topics)

| Model | Finishes (EOS) | Empty | Line count fits form | Rhyme score |
|---|---:|---:|---:|---:|
| Base Pythia-1.4B | 25% | 10% | 26% | 0.01 |
| SFT 410M | 100% | 0% | 80% | 0.03 |
| SFT 1.4B | 100% | 0% | 89% | 0.02 |
| GRPO 1.4B | 100% | 0% | **99%** | 0.02 |
| Teacher (reference) | — | — | 100% | 0.67 |

- **The base model does not write poems on request.** It continues the prompt with catalogue entries, notes or old verse, and usually never stops.
- **SFT fixes this.** Every output is a complete, fluent, finished poem with the right shape.
- **GRPO perfects the form.** Sonnet line counts go from 63% to 100%. It also anchors the poem on its topic, but almost every poem now opens with "The *topic*…".
- **Neither learned to rhyme.** Student rhyme scores are about 0.02, against 0.67 for the teacher. Rhyme needs planning a line ahead, and Pythia's tokens carry no sound information. GRPO could not help: almost no sampled poem rhymed, so the rhyme reward gave no signal.
- Validation loss fell from 3.30 to 2.25 for the 1.4B model, and from 3.55 to 2.58 for the 410M model.

Full metrics are in `runs/summary.md`, and samples in `runs/*/eval/samples.md`.

## Try it

### In Colab or any notebook

The released models download from Hugging Face. To run the demo notebook, open [`Nectar_demo.ipynb`](https://huggingface.co/RuiqiLuo/Nectar-1.4B/blob/main/Nectar_demo.ipynb) in Colab, or run:

```python
!pip -q install -U transformers
!wget -q https://huggingface.co/RuiqiLuo/Nectar-1.4B/resolve/main/nectar.py -O nectar.py
from nectar import write_poem

print(write_poem("winter"))                          # Nectar-1.4B, any form
print(write_poem("fox", form="haiku"))
print(write_poem("moon", model="410M"))              # Nectar-410M
print(write_poem(prompt="Could you write me a poem about rain?"))
```

### From local training runs

To call a model from a local run, run `train/pipeline.sh` in the training environment first to produce the weights under `runs/`.

```bash
conda activate nectar
python poem.py --topic love                          # GRPO 1.4B
python poem.py --topic winter --form haiku -n 3
python poem.py --topic fox --models base sft grpo    # compare models
python poem.py -i                                    # interactive
```

Models: `base`, `sft410`, `sft`, `grpo`. Forms: `free_verse`, `haiku`, `rhymed_quatrains`, `couplets`, `sonnet`.

## Layout

| Path | Contents |
|---|---|
| `distill/` | topic building (`wordnet_topics.py`), tasks (`build_tasks.py`), teacher generation (`generate.py`, `ollama_pool.sh`), phrasings (`templates.py`) |
| `train/` | filtering, SFT, GRPO, evaluation, and the end-to-end `pipeline.sh` |
| `showcase/` | side-by-side generation for the comparison site |
| `hub/` | Hugging Face release: `nectar.py`, demo notebook, model cards, `release.py` (export fp16 + upload) |
| `poem.py` | write poems with any trained model |
| `PROJECT_LOG.md` | decisions and progress log |

## Data and license

The full data is public as **[Nectar-Poems](https://huggingface.co/datasets/RuiqiLuo/Nectar-Poems)** on Hugging Face:

| Config | Rows | Contents |
|---|---:|---|
| `default` | 44,109 / 908 / 7,971 | filtered train, validation, and held-out test splits |
| `raw` | 54,204 | every teacher poem, with `kept` and `drop_reason` from the filter |
| `topics` | 9,034 | topic words with their WordNet category and train / held-out split |

Each poem has `topic`, `category`, `form`, `tone` and `poem`. Things to know about the data:

- **Machine-generated.** All poems were written by Qwen3.8 27B and were not reviewed by people. Some are odd, dark (several tones are bitter, eerie or angry) or loose about rare topics.
- **Show, don't tell.** Poems rarely name their topic: 1.9% of *feeling* poems contain the topic word, and 4–8% in other categories.
- **Openings.** About 70% of poems start with "The".
- **English only.** Many topics are rare words (*sild*, *eubacteria*), because whole WordNet categories were kept.

Licenses:

- Code, models and data are released under [Apache-2.0](LICENSE).
- Topic words come from WordNet (Princeton WordNet license).
- The models are fine-tuned from EleutherAI Pythia (Apache-2.0).
- The poems are outputs of the Qwen model; check its license terms for your use.
