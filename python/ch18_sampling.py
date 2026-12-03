# Chapter 18. Sampling strategies: temperature, top-k, top-p — in pure Python.
#
# We take a fixed distribution of logits and see how the different "knobs" change
# the probabilities of choosing the next token. This is the math inside
# sampleNextCharacter from Training.swift (companion repository).
#
# Run:
#     python3 ch18_sampling.py

import math

vocab = ["the", "a", "cat", "dog", "quantum"]
logits = [2.0, 1.5, 1.0, 0.5, -1.0]   # "raw scores" from the model


def softmax(xs, temperature=1.0):
    """softmax with temperature: the logits are divided by t before exponentiation."""
    scaled = [x / temperature for x in xs]
    m = max(scaled)
    e = [math.exp(x - m) for x in scaled]
    s = sum(e)
    return [v / s for v in e]


def rounded(x):
    """Round half away from zero, like Swift's .rounded()."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def show(title, probs):
    print(title)
    for w, p in zip(vocab, probs):
        bar = "█" * rounded(p * 40)
        print(f"  {w:<8} {p:.3f} {bar}")
    print("")


# 1. Temperature: <1 sharpens (more confident), >1 flattens (riskier).
show("temperature = 1.0 (as is):", softmax(logits))
show("temperature = 0.5 (cautious):", softmax(logits, temperature=0.5))
show("temperature = 1.5 (bold):", softmax(logits, temperature=1.5))


def top_k(probs, k):
    """top-k: keep the k most probable, zero out the rest, and renormalize."""
    threshold = sorted(probs, reverse=True)[k - 1]   # the k-th largest probability
    kept = [p if p >= threshold else 0.0 for p in probs]
    s = sum(kept)
    return [p / s for p in kept]


show("top-k = 2 (only the 2 best):", top_k(softmax(logits), 2))


def top_p(probs, p):
    """top-p (nucleus): keep the smallest set with total probability >= p."""
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)   # descending
    cumulative = 0.0
    keep = set()
    for i in order:
        keep.add(i)
        cumulative += probs[i]
        if cumulative >= p:   # as soon as we've accumulated p — stop
            break
    kept = [probs[i] if i in keep else 0.0 for i in range(len(probs))]
    s = sum(kept)
    return [v / s for v in kept]


show("top-p = 0.9 (90% nucleus):", top_p(softmax(logits), 0.9))
