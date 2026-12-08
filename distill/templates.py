"""Phrasing templates for the student's input (used when building training examples, not by the teacher).

Two families:
  - topic-only templates (no form): the student may answer in any form
  - form templates: name the form, e.g. "Write a haiku about {topic}."
Held-out templates are never used in training; they test unseen phrasings.

Sampling for a training example: 50% topic-only, 50% form.
  topic-only: canonical 30%, bare topic 20%, the 11 others share 50%
  form:       canonical-with-form 40%, the 5 others share 60%
The sampling is redone every time an example is read, so each epoch sees new phrasings.
"""
import random

TOPIC_TEMPLATES = [
    # (id, split, weight, text)
    ("t1",  "train",   30,      "Topic: {topic}\nPoem:"),          # canonical, same as Stage 2
    ("t0",  "train",   20,      "{topic}"),                        # bare topic
    ("t2",  "train",   50 / 11, "Write a poem about {topic}."),
    ("t3",  "train",   50 / 11, "Write a short poem about {topic}."),
    ("t4",  "train",   50 / 11, "Compose a poem on the subject of {topic}."),
    ("t5",  "train",   50 / 11, "Could you write me a poem about {topic}?"),
    ("t6",  "train",   50 / 11, "I'd like a poem about {topic}, please."),
    ("t7",  "train",   50 / 11, 'Write a poem inspired by the word "{topic}".'),
    ("t8",  "train",   50 / 11, "A poem about {topic}:"),
    ("t9",  "train",   50 / 11, "Poem on the theme of {topic}:"),
    ("t10", "train",   50 / 11, "Here is a poem about {topic}:"),
    ("t11", "train",   50 / 11, "Subject: {topic}"),
    ("t12", "train",   50 / 11, "Theme: {topic}\nWrite a poem."),
    ("t13", "heldout", 1,       "Please write a poem whose subject is {topic}."),
    ("t14", "heldout", 1,       "{topic} — a poem"),
    ("t15", "heldout", 1,       'Can you turn the word "{topic}" into a poem?'),
]

FORM_TEMPLATES = [
    ("f1", "train",   40, "Topic: {topic}\nForm: {form_short}\nPoem:"),
    ("f2", "train",   12, "Write a {form_long} about {topic}."),
    ("f3", "train",   12, "Compose a {form_long} on the subject of {topic}."),
    ("f4", "train",   12, "Could you write me a {form_long} about {topic}?"),
    ("f5", "train",   12, "A {form_long} about {topic}:"),
    ("f6", "train",   12, "Subject: {topic}\nForm: {form_short}"),
    ("f7", "heldout", 1,  "Please write a {form_long} whose subject is {topic}."),
]

FORM_SHORT = {"free_verse": "free verse", "haiku": "haiku", "rhymed_quatrains": "rhymed quatrains",
              "couplets": "rhyming couplets", "sonnet": "sonnet"}
FORM_LONG = {"free_verse": "free verse poem", "haiku": "haiku", "rhymed_quatrains": "poem in rhymed quatrains",
             "couplets": "poem in rhyming couplets", "sonnet": "sonnet"}

ALL_TEMPLATES = {t[0]: t for t in TOPIC_TEMPLATES + FORM_TEMPLATES}


def render(template_id, topic, form):
    _, _, _, text = ALL_TEMPLATES[template_id]
    s = text.format(topic=topic, form_short=FORM_SHORT[form], form_long=FORM_LONG[form])
    return s[0].upper() + s[1:] if text.startswith("{topic}") else s


def sample_train_template(rng: random.Random):
    family = TOPIC_TEMPLATES if rng.random() < 0.5 else FORM_TEMPLATES
    pool = [t for t in family if t[1] == "train"]
    return rng.choices(pool, weights=[t[2] for t in pool])[0][0]


def heldout_template_ids():
    return [t[0] for t in TOPIC_TEMPLATES + FORM_TEMPLATES if t[1] == "heldout"]


def is_form_template(template_id):
    return template_id.startswith("f")
