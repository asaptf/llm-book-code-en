# Chapter 3. Tokenization from scratch — in pure Python.
#
# The simplest tokenizer: character-level. We build a vocabulary of the text's
# unique characters and learn to encode text into numbers and back. Real models
# add BPE merges on top (see the companion repo, mini-gpt/Sources/MiniGPT/Corpus.swift),
# but the idea "text ↔ list of numbers" is exactly this.
#
# Run:
#     python3 ch03_tokenize.py

text = "Tokenization is simple."

# 1. Vocabulary: the text's unique characters, sorted for reproducibility.
chars = sorted(set(text))

# 2. Two lookup tables: character -> id and id -> character.
stoi = {c: i for i, c in enumerate(chars)}   # string-to-index
itos = {i: c for i, c in enumerate(chars)}   # index-to-string


# 3. encode: text -> list of token ids. decode: back again.
def encode(s):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


ids = encode(text)

print(f"Original text: {text}")
print(f"Vocabulary size: {len(chars)} characters")
print(f"Characters in text: {len(text)}, tokens: {len(ids)}")
print(f"Tokens (id): {ids}")
print("-" * 40)

# Show the mapping of the first characters to their ids.
for c in chars[:8]:
    print(f"  '{c}' → {stoi[c]}")

print("-" * 40)
# Check reversibility: list of ids -> original text without loss.
restored = decode(ids)
print(f"Restored: {restored}")
assert restored == text, "Tokenization must be reversible!"
print("Reversibility confirmed ✓")
