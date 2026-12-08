"""Nectar: small language models that write a poem about any topic.

    from nectar import write_poem
    print(write_poem("winter"))                    # any form
    print(write_poem("winter", form="haiku"))      # a chosen form
    print(write_poem(prompt="Could you write me a poem about rain?"))   # your own wording

Models: "1.4B" (RuiqiLuo/Nectar-1.4B, default) and "410M" (RuiqiLuo/Nectar-410M),
or any Hugging Face repo id / local folder with the same format.
Forms: free_verse, haiku, rhymed_quatrains, couplets, sonnet.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {"1.4B": "RuiqiLuo/Nectar-1.4B", "410M": "RuiqiLuo/Nectar-410M"}
FORMS = {"free_verse": "free verse", "haiku": "haiku", "rhymed_quatrains": "rhymed quatrains",
         "couplets": "rhyming couplets", "sonnet": "sonnet"}
_ALIASES = {"free verse": "free_verse", "freeverse": "free_verse", "quatrains": "rhymed_quatrains",
            "rhymed quatrains": "rhymed_quatrains", "quatrain": "rhymed_quatrains",
            "rhyming couplets": "couplets", "couplet": "couplets"}
_cache = {}


def _form(form):
    if form is None:
        return None
    f = str(form).strip().lower()
    f = _ALIASES.get(f, f.replace("-", "_"))
    if f not in FORMS:
        raise ValueError(f"unknown form {form!r}; choose from {list(FORMS)}")
    return f


def build_prompt(topic=None, form=None, prompt=None):
    """The text the model sees. These are the phrasings it was trained on."""
    if prompt:
        return prompt.strip() + "\n\n"
    if not topic:
        raise ValueError("give a topic or a prompt")
    form = _form(form)
    if form:
        return f"Topic: {topic}\nForm: {FORMS[form]}\nPoem:\n\n"
    return f"Topic: {topic}\nPoem:\n\n"


def load(model="1.4B"):
    """Load (once) and return (tokenizer, model). Uses the GPU in fp16 when there is one."""
    path = MODELS.get(model, MODELS.get(str(model).upper(), model))
    if path not in _cache:
        cuda = torch.cuda.is_available()
        tok = AutoTokenizer.from_pretrained(path)
        tok.pad_token = tok.pad_token or tok.eos_token
        dtype = torch.float16 if cuda else torch.float32
        try:
            m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
        except TypeError:   # older transformers
            m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
        _cache[path] = (tok, m.to("cuda" if cuda else "cpu").eval())
    return _cache[path]


@torch.no_grad()
def write_poem(topic=None, form=None, model="1.4B", n=1, temperature=0.8, top_p=0.9,
               max_new_tokens=320, seed=None, prompt=None):
    """Write n poems. Returns a string when n == 1, otherwise a list of strings."""
    tok, m = load(model)
    if seed is not None:
        torch.manual_seed(seed)
    enc = tok([build_prompt(topic, form, prompt)] * n, return_tensors="pt").to(m.device)
    out = m.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                     max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                     eos_token_id=tok.eos_token_id)
    poems = []
    for row in out[:, enc["input_ids"].shape[1]:]:
        ids = row.tolist()
        ended = tok.eos_token_id in ids
        ids = ids[: ids.index(tok.eos_token_id)] if ended else ids
        poems.append(tok.decode(ids, skip_special_tokens=True).strip() + ("" if ended else "\n[...]"))
    return poems[0] if n == 1 else poems


if __name__ == "__main__":
    import sys
    print(write_poem(" ".join(sys.argv[1:]) or "winter"))
