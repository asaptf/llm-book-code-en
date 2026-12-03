# Chapter 11. A full transformer block (pre-LN, with residual connections) — in pure Python.
#
# We assemble everything from Part III into one block:
#   h   = x + Attention(LayerNorm(x))      # sub-layer 1: "communication" between words
#   out = h + FFN(LayerNorm(h))            # sub-layer 2: "thinking" within a word
# Residual connections (x + ...) let the gradient flow through dozens of such blocks.
#
# Run:
#     python3 ch11_block.py
#
# The production version is in the companion repository: mini-gpt/Sources/MiniGPT/GPT.swift

import math

d = 4
eps = 1e-5


# --- vector addition (needed for residual connections) ---
def vadd(a, b):
    return [x + y for x, y in zip(a, b)]


# --- LayerNorm: bring the vector to zero mean and unit variance ---
def layer_norm(v):
    mean = sum(v) / len(v)
    var = sum((x - mean) * (x - mean) for x in v) / len(v)
    denom = math.sqrt(var + eps)
    return [(x - mean) / denom for x in v]   # gamma = 1, beta = 0 for simplicity


# --- causal self-attention (from chapter 8), identity projections ---
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def causal_self_attention(X):
    scale = 1.0 / math.sqrt(d)
    result = []
    for i in range(len(X)):
        w = softmax([dot(X[i], X[j]) * scale for j in range(i + 1)])
        o = [0.0] * d
        for j in range(i + 1):
            for k in range(d):
                o[k] += w[j] * X[j][k]
        result.append(o)
    return result


# --- feed-forward (from chapter 9) ---
def gelu(x):
    return 0.5 * x * (1 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def linear(x, W, b):
    return [bias + sum(xi * wi for xi, wi in zip(x, row)) for row, bias in zip(W, b)]


d_ff = 16


def wv(i, j):
    return math.sin(i * 7 + j * 3) * 0.3


W1 = [[wv(i, j) for j in range(d)] for i in range(d_ff)]
W2 = [[wv(i, j) for j in range(d_ff)] for i in range(d)]
b1, b2 = [0.0] * d_ff, [0.0] * d


def ffn(x):
    return linear([gelu(v) for v in linear(x, W1, b1)], W2, b2)


# --- ONE TRANSFORMER BLOCK ---
def transformer_block(X):
    attn = causal_self_attention([layer_norm(v) for v in X])   # Attention(LN(x))
    h = [vadd(x, a) for x, a in zip(X, attn)]                  # x + ...  (residual connection)
    ff = [ffn(layer_norm(v)) for v in h]                       # FFN(LN(h))
    return [vadd(a, b) for a, b in zip(h, ff)]                 # h + ...  (residual connection)


def rounded(x):
    """Round half away from zero, like Swift's .rounded()."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


X = [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]]
print("Input (3 tokens, d=4):")
for i, v in enumerate(X):
    print(f"  token {i + 1}: {v}")
print("Block output (same 3×4 shape, but with context taken into account):")
for i, v in enumerate(transformer_block(X)):
    print(f"  token {i + 1}: {[rounded(x * 1000) / 1000 for x in v]}")
