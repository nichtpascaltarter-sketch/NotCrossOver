#!/usr/bin/env python3
"""Writes test cases for tests/tokenizer_test.cpp with the original tokenizer:

  python3 make_tokenizer_vectors.py tokenizer.json OUT [number of random cases] [seed] [text file ...]
"""
import random
import struct
import sys

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
count = int(sys.argv[3]) if len(sys.argv) > 3 else 200
rnd = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
FIXED = [
    "", " ", "\n", "Hello, world!", "It's IT'S don't DON'T we'll 'LL x'\u017fx they'Re", "a  b   c\t\td \n\n  e\r\n\r\nf   ", "1234567890 3.14159 1,000,000",
    "Grüße aus Zürich – schönes Wochenende! Straße, ÄÖÜ, ß", "https://example.com/a/b?c=d&e=f#g", "def f(x):\n    return x ** 2  # square\n\n\nclass A:\n\tpass\n",
    "你好，世界！今天天气怎么样？", "こんにちは、元気ですか？ カタカナ", "안녕하세요", "Привет, как дела?", "مرحبا بالعالم", "שלום עולם", "नमस्ते दुनिया", "สวัสดีครับ", "👋🏽 👨‍👩‍👧‍👦 🇩🇪 ❤️",
    "<|message_user|><|end_message|>", "e\u0301 a\u0308\u0323 \u0301x", "ǅ ǈ ABCdef ABCか かABC", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "/// // / \n/\n//\r\n/", "\u00a0\u2003\u3000 x \u200b y", "²³¹ ½ ⅷ ٣٤٥٦", "=" * 300, " " * 200 + "x",
]
ALPHABETS = [
    "abcdefghijklmnopqrstuvwxyz     ", "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'  ", "0123456789 .,", " \t\n\r\u00a0\u3000", "'stmdrevlSTMDREVL \u017f\u212a", "aA\u0301\u4e2d1 /\n'",
    "äöüßÄÖÜéèêñçøå ", "{}[]()<>;:+-*/=!&|^%$#@~`\\\"'\n ", "的一是不了人我在有他这为之大来以个中上们，。", "\U0001f600\U0001f44d\U0001f3fd\u200d\ufe0f\U0001f468\U0001f469 ", "aab", "\u01c5\u02b0\u0903\u0660\u2160x ",
]


def random_text():
    kind = rnd.random()
    n = rnd.choice([1, 2, 3, 5, 8, 13, 30, 80, 250])
    if kind < 0.7:
        a = rnd.choice(ALPHABETS)
        return "".join(rnd.choice(a) for _ in range(n))
    if kind < 0.85:
        a = "".join(ALPHABETS)
        return "".join(rnd.choice(a) for _ in range(n))
    out = []
    while len(out) < n:
        c = rnd.choice([rnd.randrange(0x80), rnd.randrange(0x3000), rnd.randrange(0x110000)])
        if not 0xD800 <= c < 0xE000:
            out.append(chr(c))
    return "".join(out)


texts = FIXED + [random_text() for _ in range(count)]
for name in sys.argv[5:]:
    body = open(name, encoding="utf-8", errors="replace").read()
    texts += [body, *(body[a:a + 700] for a in range(0, len(body), 700))]
with open(sys.argv[2], "wb") as f:
    for t in texts:
        ids = []
        # special tokens in the text must stay text: the model part without the added tokens
        for piece, _ in tok.pre_tokenizer.pre_tokenize_str(t):
            ids += [x.id for x in tok.model.tokenize(piece)]
        raw = t.encode("utf-8")
        f.write(struct.pack("<I", len(raw)) + raw + struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
print(len(texts), "cases")
