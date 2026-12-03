# Chapter 10. Positional encoding (sinusoidal) — in pure Python.
#
# We give each position in the text a unique signature vector made of sines and cosines
# of different frequencies. It's added to the word's embedding — and the model starts to
# "sense" word order. We show that the codes are unique and that similarity decays with distance.
#
# Run:
#     python3 ch10_positional.py

import math


def positional_encoding(pos, d):
    """PE(pos, 2i)   = sin(pos / 10000^(2i/d))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d))"""
    pe = [0.0] * d
    for i in range(d // 2):
        freq = 1.0 / math.pow(10000.0, (2 * i) / d)
        pe[2 * i] = math.sin(pos * freq)       # even dimensions — sine
        pe[2 * i + 1] = math.cos(pos * freq)   # odd ones — cosine
    return pe


def cos_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb)


# 1. Uniqueness: print the codes of the first positions at a small d = 8 (so they fit).
print("Each position's code is unique (d = 8):")
for pos in range(6):
    pe = [f"{v:+.2f}" for v in positional_encoding(pos, 8)]
    print(f"  pos {pos}: [{', '.join(pe)}]")

# 2. Closeness: at a realistic dimension d = 64, similarity smoothly decays with distance.
d = 64
print(f"\nSimilarity of position 0 with the others (d = {d}) — decays with distance:")
p0 = positional_encoding(0, d)
for pos in range(1, 6):
    sim = cos_sim(p0, positional_encoding(pos, d))
    print(f"  pos 0 ↔ pos {pos}: {sim:.3f}")
