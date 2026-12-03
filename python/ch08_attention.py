# Chapter 8. Self-attention with a causal mask — in pure Python.
#
# We show the heart of the transformer on three toy tokens: how each word
# gathers context by comparing its query (Q) with the keys (K) of the other words
# and summing their values (V) with attention weights. The causal mask forbids
# "peeking into the future" — exactly as during generation in GPT.
#
# Run:
#     python3 ch08_attention.py
#
# The full multi-head attention implementation is in the companion repository:
#   mini-gpt/Sources/MiniGPT/GPT.swift

import math

# 3 tokens, embeddings of dimension d = 4 (toy).
X = [
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
]
n = len(X)
d = len(X[0])
scale = 1.0 / math.sqrt(d)   # the divisor 1/√d for stability

# The Q, K, V projections. To focus on the idea of attention itself, we take
# identity matrices → Q = K = V = X. In a real model these are learnable
# matrices Wq, Wk, Wv (see the engineering aside in the chapter).
Q = K = V = X


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


# For each token i we compute attention over tokens j (causal mask: j <= i).
for i in range(n):
    # 1. score(i, j) = (Q_i · K_j) / √d — but only for j <= i (don't look ahead).
    scores = [dot(Q[i], K[j]) * scale for j in range(i + 1)]

    # 2. softmax over the available positions → attention weights (sum to 1).
    weights = softmax(scores)

    # 3. output = weighted sum of the values V_j.
    out = [0.0] * d
    for j in range(i + 1):
        for k in range(d):
            out[k] += weights[j] * V[j][k]

    w = ", ".join(f"{x:.2f}" for x in weights)
    o = ", ".join(f"{x:.2f}" for x in out)
    print(f"token {i + 1}: weights=[{w}]  →  out=[{o}]")
