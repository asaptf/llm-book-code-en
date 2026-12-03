# Chapter 6. The forward pass of a tiny neural network — in pure Python.
#
# A two-layer network: 3 inputs -> a hidden layer of 4 neurons (ReLU) -> 1 output.
# No ML libraries: every multiplication is visible.
#
# Run:
#     python3 ch06_forward.py

import math


def relu(x):
    """ReLU activation: zero out the negative, pass the positive through."""
    return max(0.0, x)


def identity(x):
    """Identity activation — "leave as is" (for the output layer)."""
    return x


def neuron(x, w, b):
    """One neuron: weighted sum of inputs + bias (no activation)."""
    return sum(xi * wi for xi, wi in zip(x, w)) + b


def layer(x, W, b, activation):
    """Layer: apply each neuron (a row of W) to the input x, then the activation."""
    return [activation(neuron(x, row, bias)) for row, bias in zip(W, b)]


# --- The network's weights (in reality they're learned; here set by hand) ---
W1 = [
    [0.5, -0.2, 0.1],
    [0.3, 0.8, -0.5],
    [-0.4, 0.2, 0.9],
    [0.1, 0.1, 0.1],
]
b1 = [0.0, 0.1, -0.2, 0.05]

W2 = [[0.7, -0.6, 0.2, 1.0]]   # one output neuron, 4 weights
b2 = [0.0]


def forward(x):
    """Forward pass: input -> hidden layer (ReLU) -> output (no activation)."""
    h = layer(x, W1, b1, relu)
    y = layer(h, W2, b2, identity)
    return h, y


def rounded(x):
    """Round half away from zero, like Swift's .rounded()."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def r(v):
    return [rounded(x * 1000) / 1000 for x in v]


x = [1.0, 2.0, -1.0]
h, y = forward(x)
print(f"Input:          {x}")
print(f"Hidden layer:   {r(h)}")
print(f"Network output: {r(y)}")
