---
license: apache-2.0
language: en
task_categories: [text-generation]
tags: [poetry, synthetic, distillation, wordnet]
size_categories: [10K<n<100K]
pretty_name: Nectar Poems
configs:
- config_name: default
  default: true
  data_files:
  - {split: train, path: data/train.parquet}
  - {split: validation, path: data/validation.parquet}
  - {split: test, path: data/test.parquet}
- config_name: raw
  data_files:
  - {split: train, path: data/raw.parquet}
- config_name: topics
  data_files:
  - {split: train, path: data/topics.parquet}
---

# Nectar Poems

54,204 short English poems written by a teacher model (Qwen3.8 27B) for 9,034 topic words, each in a given form and tone. It is the training data of the [Nectar-1.4B](https://huggingface.co/RuiqiLuo/Nectar-1.4B) and [Nectar-410M](https://huggingface.co/RuiqiLuo/Nectar-410M) poem models.

```python
from datasets import load_dataset
ds = load_dataset("RuiqiLuo/Nectar-Poems")              # train / validation / test
raw = load_dataset("RuiqiLuo/Nectar-Poems", "raw")      # every poem, with the filter's verdict
topics = load_dataset("RuiqiLuo/Nectar-Poems", "topics")
```

## Configs

| config | split | rows | contents |
|---|---|---:|---|
| `default` | train | 44,109 | filtered poems on training topics |
| | validation | 908 | filtered poems on 2% of training topics (used for validation loss) |
| | test | 7,971 | filtered poems on held-out topics, never seen in training |
| `raw` | train | 54,204 | every teacher poem, with `kept`, `drop_reason` and `done_reason` |
| `topics` | train | 9,034 | topic words with their category and train/heldout split |

Fields: `id`, `topic`, `category`, `topic_split` (train or heldout), `form`, `tone`, `poem`. Stanzas are separated by a blank line.

## How it was made

**Topics.** WordNet sorts every English noun into 26 categories; a word gets the category of its first (most common) sense. We kept 9 whole categories, with every single-word, lowercase, uninflected noun in them and no frequency threshold:

| category | topics | examples |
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

15% of each category is held out (seed 0). Many topics are rare words (e.g. *sild*, *eubacteria*).

**Poems.** Each topic got 6 poems: 2 free verse, plus 1 haiku, 1 in rhymed quatrains, 1 in rhyming couplets and 1 sonnet. Each poem has a random tone: tender, playful, bitter, quiet, eerie, hopeful, angry or nostalgic. The teacher ran through Ollama with thinking off, temperature 0.9, top-p 0.95. It was asked to write clearly about the topic, follow the form exactly, use concrete images, avoid a list of clichés (*whisper*, *tapestry*, *ethereal*, ...), and output only the poem.

**Filter.** A poem is dropped if it did not finish, has a title or commentary, contains non-English characters, has the wrong line count for its form, repeats a line, repeats too many 4-grams, or duplicates another poem. 52,988 of 54,204 poems were kept (98%). Most drops were free verse (line count) and sonnets (line count).

| form | kept |
|---|---:|
| free verse | 17,423 |
| haiku | 8,998 |
| couplets | 8,976 |
| rhymed quatrains | 8,945 |
| sonnet | 8,646 |

## Things to know

- **Show, don't tell.** The poems rarely name their topic: only 1.9% of *feeling* poems contain the topic word, and 4–8% in other categories. A poem about *love* is usually a scene (a kettle, a coffee ring), not the word.
- **Opening.** About 70% of poems start with "The".
- Rhymed forms mostly rhyme; the line count rules are checked but syllable counts and meter are not.
- All poems are machine-generated and unreviewed by people. Some may be odd, dark (several tones are), or factually loose about rare topics.

## Code

Topic building, generation, filtering and training: <https://github.com/RuiqiLuo/Nectar>

## License

Apache-2.0. The topic words come from WordNet (Princeton WordNet license). The poems are outputs of the Qwen model; check its license terms for your use.
