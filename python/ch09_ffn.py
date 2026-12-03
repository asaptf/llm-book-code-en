# Chapter 9. The transformer's feed-forward network (FFN) — in pure Python.
#
# The FFN processes EACH token separately: it expands its vector (usually ×4),
# passes it through the GELU nonlinearity, and shrinks it back. This, it's believed,
# is where the lion's share of the model's "knowledge" is stored.
#
# Run:
#     python3 ch09_ffn.py
#
# The production version is in the companion repository: mini-gpt/Sources/MiniGPT/GPT.swift

import math


def gelu(x):
    """GELU — a smooth activation (tanh approximation), as in GPT.
    Similar to ReLU, but with no kink: negative values are dampened smoothly."""
    return 0.5 * x * (1.0 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def linear(x, W, b):
    """Linear layer: y_i = (row W_i · x) + b_i. Output size = the number of rows of W."""
    return [bias + sum(xi * wi for xi, wi in zip(x, row)) for row, bias in zip(W, b)]


d_model = 4   # the token vector's dimension
d_ff = 16     # the "expanded" inner dimension (×4)


def w(i, j):
    """We fill the weights with a deterministic formula (instead of random) — for reproducibility."""
    return math.sin(i * 7 + j * 3) * 0.3


W1 = [[w(i, j) for j in range(d_model)] for i in range(d_ff)]   # d_ff × d_model
b1 = [0.0] * d_ff
W2 = [[w(i, j) for j in range(d_ff)] for i in range(d_model)]   # d_model × d_ff
b2 = [0.0] * d_model


def ffn(x):
    """FFN(x) = W2 · GELU(W1·x + b1) + b2"""
    hidden = [gelu(v) for v in linear(x, W1, b1)]   # expand to d_ff and apply GELU
    return linear(hidden, W2, b2)                   # shrink back to d_model


def rounded(x):
    """Round half away from zero, like Swift's .rounded()."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


# Show the shape of the GELU activation.
print("GELU smoothly attenuates negative inputs:")
for x in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
    print(f"  gelu({x:+.1f}) = {gelu(x):+.3f}")

x = [1.0, 0.5, -0.5, 2.0]
print(f"\nFFN input:  {x}")
print(f"FFN output: {[rounded(v * 1000) / 1000 for v in ffn(x)]}")
