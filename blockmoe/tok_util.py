# -*- coding: utf-8 -*-
"""Version-proof helpers for our own BPE tokenizer file."""
import json


def vocab_size(tok_path):
    """Read vocab size directly from tokenizer JSON (survives tokenizers API changes)."""
    with open(tok_path, encoding="utf-8") as f:
        d = json.load(f)
    return len(d["model"]["vocab"])


def special_id(tok_path, content):
    with open(tok_path, encoding="utf-8") as f:
        d = json.load(f)
    for t in d.get("added_tokens", []):
        if t.get("content") == content:
            return int(t["id"])
    raise KeyError(content)
