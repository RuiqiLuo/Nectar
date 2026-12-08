"""Rule-based poem checks shared by data filtering, evaluation and GRPO rewards."""
import re

import pronouncing

FORMS = ["free_verse", "haiku", "rhymed_quatrains", "couplets", "sonnet"]


def lines(poem):
    return [l.strip() for l in poem.splitlines() if l.strip()]


def words(text):
    return re.findall(r"[a-z']+", text.lower())


def repeat4(text):
    """Fraction of word 4-grams that repeat an earlier 4-gram (0 = no repetition)."""
    w = words(text)
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def line_count_ok(form, n):
    if form == "haiku":
        return n == 3
    if form == "sonnet":
        return n == 14
    if form == "rhymed_quatrains":
        return n % 4 == 0 and 8 <= n <= 16
    if form == "couplets":
        return n % 2 == 0 and 6 <= n <= 16
    if form == "free_verse":
        return 4 <= n <= 30
    return 3 <= n <= 30  # unknown form: any reasonable poem length


def _last_word(line):
    w = words(line)
    return w[-1] if w else None


def _rhymes(a, b):
    """True/False if both words are in the CMU dictionary, else None."""
    if not a or not b:
        return None
    pa, pb = pronouncing.phones_for_word(a), pronouncing.phones_for_word(b)
    if not pa or not pb:
        return None
    if a == b:
        return False  # repeating the same word is not a rhyme
    ra = {pronouncing.rhyming_part(p) for p in pa}
    rb = {pronouncing.rhyming_part(p) for p in pb}
    return bool(ra & rb)


def rhyme_pairs(form, n):
    """Line-index pairs that should rhyme for this form (0-based)."""
    if form == "couplets":
        return [(i, i + 1) for i in range(0, n - 1, 2)]
    if form == "rhymed_quatrains":
        return [p for s in range(0, n - 3, 4) for p in ((s, s + 2), (s + 1, s + 3))]
    if form == "sonnet" and n == 14:
        return [(0, 2), (1, 3), (4, 6), (5, 7), (8, 10), (9, 11), (12, 13)]
    return []


def rhyme_score(form, poem):
    """Share of required rhyme pairs that rhyme, over pairs we can check; None if not a rhymed form."""
    ls = lines(poem)
    pairs = rhyme_pairs(form, len(ls))
    if not pairs:
        return None
    res = [_rhymes(_last_word(ls[i]), _last_word(ls[j])) for i, j in pairs]
    res = [r for r in res if r is not None]
    return sum(res) / len(res) if res else None


def has_repeated_lines(poem):
    ls = [l.lower() for l in lines(poem)]
    return len(ls) != len(set(ls))


def mentions_topic(topic, poem):
    """Crude relevance proxy: the topic word (or its stem) appears in the poem."""
    t = topic.lower()
    stem = t[:-1] if t.endswith("s") and len(t) > 4 else t
    return stem in poem.lower()
