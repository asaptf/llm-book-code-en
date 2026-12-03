# Chapter 17. Autoregressive generation — a toy, in pure Python.
#
# The real generate() from Training.swift runs a trained model. To show the generation
# LOOP itself in runnable form, we replace the model with the simplest bigram statistics:
# from the last character we take the distribution of the next one from frequencies in the text,
# sample with temperature, append, repeat. The loop is exactly as in generate().
#
# Run:
#     python3 ch17_generate.py

import math

MASK64 = (1 << 64) - 1


class SplitMix64:
    """A seeded generator (SplitMix64), so the output is reproducible between runs.
    The same generator as in the Swift version, so the text comes out the same too."""

    def __init__(self, seed):
        self.state = seed

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def random(self):
        """A number in [0, 1): the low 53 bits × 2^-53 — the same as Double.random(in:) in Swift."""
        return (self.next() & ((1 << 53) - 1)) * 2.0 ** -53


rng = SplitMix64(seed=7)

text = ("to be or not to be that is the question\n"
        "whether tis nobler in the mind to suffer")

# Bigrams: for each character — counts of which character came next.
counts = {}
for a, b in zip(text, text[1:]):
    counts.setdefault(a, {})
    counts[a][b] = counts[a].get(b, 0) + 1


def sample_next(after, temperature):
    """Sample the next character: logits = log(count), divide by the temperature,
    softmax, draw from the categorical distribution. (The same as sampleNextCharacter.)"""
    nxt = counts.get(after)
    if not nxt:
        return None
    items = sorted(nxt.items())   # sort by character — the order doesn't depend on the dict
    scores = [math.log(n) / temperature for _, n in items]
    m = max(scores)
    probs = [math.exp(s - m) for s in scores]
    total = sum(probs)
    probs = [p / total for p in probs]
    r = rng.random()
    cumulative = 0.0
    for (ch, _), p in zip(items, probs):
        cumulative += p
        if r < cumulative:
            return ch
    return items[-1][0]


def generate(start, length, temperature):
    """The autoregressive loop: append one character at a time."""
    out, cur = [start], start
    for _ in range(length):
        nxt = sample_next(cur, temperature)
        if nxt is None:
            break
        out.append(nxt)
        cur = nxt
    return "".join(out)


print("The same loop as in generate(): sample → append → repeat.")
print(f"temp 0.5 (cautious): {generate('t', 50, 0.5)}")
print(f"temp 1.0 (as is):    {generate('t', 50, 1.0)}")
print("\n(Bigrams see only 1 character back — hence the incoherence. The transformer sees the whole context.)")
