# Chapter 15. The data and tokenizer logic from mini-gpt — in pure Python.
#
# This is a simplified, self-contained version of Corpus.swift from the companion repository:
# vocabulary → encoding → train/val split → batch (x, y), where y is x shifted
# by one position (for each position y stores "the next character").
# The production version (with MLX tensors) is mini-gpt/Sources/MiniGPT/Corpus.swift.
#
# Run:
#     python3 ch15_corpus_demo.py

text = "hello, world! hello, GPT!"

# 1. Vocabulary = unique characters, sorted (determinism between runs).
itos = sorted(set(text))
stoi = {c: i for i, c in enumerate(itos)}


def encode(s):
    return [stoi[c] for c in s if c in stoi]


def decode(ids):
    return "".join(itos[i] for i in ids)


data = encode(text)
print(f"Text: {text}")
print(f"Vocabulary size: {len(itos)} characters")
print(f"Encoded into {len(data)} tokens")

# 2. train/val split — the first 90% for training, the tail for validation.
split_point = int(len(data) * 0.9)
train_data = data[:split_point]
val_data = data[split_point:]
print(f"train/val: {len(train_data)} / {len(val_data)}")

# 3. One training example: x = a window, y = the same window shifted by 1 character.
block_size = 8
i = 0   # fix the start for reproducible output (in training it's random)
x = train_data[i:i + block_size]
y = train_data[i + 1:i + 1 + block_size]
print(f'\nx (context): {x}  → "{decode(x)}"')
print(f'y (target):  {y}  → "{decode(y)}"')

# One window of block_size characters = block_size examples "context → next character":
print("\nWhat we learn from this window:")
for t in range(block_size):
    ctx = decode(x[:t + 1])
    nxt = decode([y[t]])
    print(f"  \"{ctx}\" → '{nxt}'")
