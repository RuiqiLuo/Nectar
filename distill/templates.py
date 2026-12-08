"""Phrasing templates for the student's input (used when building the training set, not by the teacher).

Templates 13-15 are held out: never used in training, only to test unseen phrasings.
Form-aware variants (e.g. "Write a haiku about {topic}.") are still to be designed.
"""

TEMPLATES = [
    # (id, split, text)
    (1,  "train",   "Topic: {topic}\nPoem:"),          # canonical, same as Stage 2
    (0,  "train",   "{topic}"),                        # bare topic
    (2,  "train",   "Write a poem about {topic}."),
    (3,  "train",   "Write a short poem about {topic}."),
    (4,  "train",   "Compose a poem on the subject of {topic}."),
    (5,  "train",   "Could you write me a poem about {topic}?"),
    (6,  "train",   "I'd like a poem about {topic}, please."),
    (7,  "train",   'Write a poem inspired by the word "{topic}".'),
    (8,  "train",   "A poem about {topic}:"),
    (9,  "train",   "Poem on the theme of {topic}:"),
    (10, "train",   "Here is a poem about {topic}:"),
    (11, "train",   "Subject: {topic}"),
    (12, "train",   "Theme: {topic}\nWrite a poem."),
    (13, "heldout", "Please write a poem whose subject is {topic}."),
    (14, "heldout", "{topic} — a poem"),
    (15, "heldout", 'Can you turn the word "{topic}" into a poem?'),
]
