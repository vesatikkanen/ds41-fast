#!/usr/bin/env python3
"""Writes include/ds41_draft_vocab_ids.hpp: the token ids whose text needs no other script than Latin or Greek.

    python3 tools/make_draft_vocab.py path/to/tokenizer.json include/ds41_draft_vocab_ids.hpp

The rule reads the tokenizer and the Unicode character data, nothing else. An id is kept if every letter and every mark
on a letter in its text is Latin or Greek and it has no East Asian punctuation. Digits, punctuation, symbols and emoji
have no script. Special tokens are kept, and so are ids whose bytes are only a part of a character.
Used by include/ds41_draft_vocab.hpp for drafts, which only guess.
"""
import json
import sys
import unicodedata

VOCAB, FIRST_SPECIAL = 129280, 128000
SCRIPTS = ("LATIN", "GREEK", "MICRO", "FEMININE", "MASCULINE", "MODIFIER", "COMBINING", "VARIATION")


def byte_table():
    """The printable stand-ins of byte-level BPE, back to bytes."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in plain]
    return {chr(b): b for b in plain} | {chr(256 + n): b for n, b in enumerate(rest)}


def other_script(c):
    if 0x3000 <= ord(c) <= 0x303F or 0xFF00 <= ord(c) <= 0xFFEF:  # East Asian punctuation and full-width forms
        return True
    return unicodedata.category(c)[0] in "LM" and not unicodedata.name(c, "?").startswith(SCRIPTS)


def keep(text, table):
    if not all(c in table for c in text):
        return True  # a special token, written as it is
    try:
        return not any(other_script(c) for c in bytes(table[c] for c in text).decode("utf-8"))
    except UnicodeDecodeError:
        return True


def words(path):
    with open(path, encoding="utf-8") as f:
        vocab = json.load(f)["model"]["vocab"]
    table, out = byte_table(), [0] * (VOCAB // 32)
    ids = {i for t, i in vocab.items() if i < FIRST_SPECIAL and keep(t, table)} | set(range(FIRST_SPECIAL, VOCAB))
    for i in ids:
        out[i >> 5] |= 1 << (i & 31)
    return out, len(ids)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    bits, count = words(sys.argv[1])
    rows = [", ".join(f"0x{w:08x}u" for w in bits[i:i + 10]) for i in range(0, len(bits), 10)]
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write("#pragma once\n\n"
                "// Written by tools/make_draft_vocab.py from the tokenizer of DeepSeek-V4.1-Flash-1214. Do not edit.\n"
                f"// Bit i: token i needs no other script than Latin or Greek. {count:,} of {VOCAB:,}.\n"
                "#include <cstdint>\n\n"
                "namespace ds41::draft_vocab {\n\n"
                f"inline constexpr int kKeptIds = {count};\n"
                f"inline constexpr uint32_t kKeptBits[{len(bits)}] = {{\n    "
                + ",\n    ".join(rows) + "};\n\n} // namespace ds41::draft_vocab\n")


if __name__ == "__main__":
    main()
