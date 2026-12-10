---
license: apache-2.0
language: en
base_model: EleutherAI/pythia-1.4b
pipeline_tag: text-generation
datasets: [RuiqiLuo/Nectar-Poems]
tags: [poetry, distillation, grpo, pythia]
---

<p align="center"><img src="https://raw.githubusercontent.com/RuiqiLuo/Nectar/main/assets/logo.svg" alt="Nectar logo" width="420"></p>

# Nectar-1.4B

Nectar-1.4B writes a short poem about any topic word, in free verse or a chosen form (haiku, rhymed quatrains, couplets, sonnet). It is Pythia-1.4B, fine-tuned on poems from a large teacher model and then trained with GRPO. The smaller [Nectar-410M](https://huggingface.co/RuiqiLuo/Nectar-410M) is SFT only.

## Quick start

Open the demo notebook in Colab: [Nectar_demo.ipynb](https://colab.research.google.com/#fileId=https://huggingface.co/RuiqiLuo/Nectar-1.4B/blob/main/Nectar_demo.ipynb)

Or in any notebook:

```python
!pip -q install -U transformers
!wget -q https://huggingface.co/RuiqiLuo/Nectar-1.4B/resolve/main/nectar.py -O nectar.py
from nectar import write_poem

print(write_poem("winter"))                          # any form
print(write_poem("winter", form="haiku"))
print(write_poem(prompt="Could you write me a poem about rain?"))
```

Forms: `free_verse`, `haiku`, `rhymed_quatrains`, `couplets`, `sonnet`.

The weights were saved with transformers 5. If loading fails, run `pip install -U transformers` and restart.

With plain `transformers`, use the prompt format the model was trained on and sample:

```python
from transformers import pipeline
gen = pipeline("text-generation", model="RuiqiLuo/Nectar-1.4B")
print(gen("Topic: winter\nForm: haiku\nPoem:\n\n", return_full_text=False)[0]["generated_text"])
```

## How it was trained

1. **Topics.** All nouns from 9 WordNet categories (feeling, animal, plant, body, food, object, phenomenon, time, location): 9,034 topic words, 15% held out for testing.
2. **Teacher poems.** Qwen3.8 27B wrote 6 poems per topic (2 free verse, plus haiku, rhymed quatrains, couplets, sonnet), each with a random tone: 54,204 poems. A rule filter kept 52,988. The data is public: [Nectar-Poems](https://huggingface.co/datasets/RuiqiLuo/Nectar-Poems).
3. **Prompts.** Each training example is shown with one of 19 phrasings (bare topic, `Topic: … Poem:`, "Write a haiku about …", and so on), re-drawn every epoch. 4 more phrasings are kept for testing only.
4. **SFT.** Full fine-tuning of EleutherAI/pythia-1.4b on the teacher poems, 2 epochs, loss on the poem only.
5. **GRPO.** 1,000 steps of reinforcement learning from the SFT model with rule-based rewards: correct line count for the form, rhyme, no repetition, finishing the poem, mentioning the topic.

## Results

On 1,355 held-out topics the model never saw in training:

| model | finishes the poem | line count fits the form | rhyme score |
|---|---:|---:|---:|
| Pythia-1.4B (no training) | 25% | 26% | 0.01 |
| Nectar-410M (SFT) | 100% | 80% | 0.03 |
| Nectar-1.4B SFT only | 100% | 89% | 0.02 |
| **Nectar-1.4B (SFT + GRPO)** | **100%** | **99%** | 0.02 |
| Teacher (Qwen 27B) | — | 100% | 0.67 |

## Limitations

- It follows the form's shape (line counts, stanzas) but has not learned to rhyme.
- GRPO taught it to mention the topic, so many poems open with "The {topic} …".
- English only. Poems are generated text and can be odd or wrong.
