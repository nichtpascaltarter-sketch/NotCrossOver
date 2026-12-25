#!/usr/bin/env python3
"""Writes test cases for tests/chat_test.cpp with the model's own chat template and tokenizer:

  python3 make_prompt_vectors.py tokenizer.json chat_template.jinja OUT [cases] [seed]

Needs: pip install tokenizers jinja2
"""
import random
import struct
import sys

import jinja2
import jinja2.ext
from tokenizers import Tokenizer


class Generation(jinja2.ext.Extension):          # the {% generation %} block of Hugging Face templates only marks the text of the assistant
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


def fail(message):
    raise ValueError(message)


tok = Tokenizer.from_file(sys.argv[1])
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = fail
template = env.from_string(open(sys.argv[2], encoding="utf-8").read())
rnd = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
PARTS = ["Hello", "What is 2+2?", "Schreibe ein Gedicht über Zürich.", "\n\n", " ", "def f(x):\n    return x", "你好", "👍🏽", "It's", "...", "  two  spaces ", "|<", "0.2", "\t", "E=mc²"]
ROLES = ["system", "user", "assistant"]
EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "max": 0.99}
count = int(sys.argv[4]) if len(sys.argv) > 4 else 300
with open(sys.argv[3], "wb") as f:
    for _ in range(count):
        messages = [{"role": "system", "content": rnd.choice(PARTS) + rnd.choice(PARTS)} for _ in range(rnd.choice([0, 0, 1, 2]))]
        for k in range(rnd.randrange(4)):
            for role in ("user", "assistant"):
                messages.append({"role": role, "content": "".join(rnd.choice(PARTS) for _ in range(rnd.randrange(6)))})
        messages.append({"role": "user", "content": "".join(rnd.choice(PARTS) for _ in range(rnd.randrange(1, 6)))})
        word = rnd.choice(list(EFFORT))
        ids = tok.encode(template.render(messages=messages, reasoning_effort=word), add_special_tokens=False).ids
        f.write(struct.pack("<dI", EFFORT[word], len(messages)))
        for m in messages:
            raw = m["content"].encode("utf-8")
            f.write(struct.pack("<II", ROLES.index(m["role"]), len(raw)) + raw)
        f.write(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
print(count, "conversations")
