# Chapter 14. Scaling laws and the Chinchilla rule — in pure Python.
#
# 1) A power law: the average loss predictably decreases as compute grows.
# 2) The Chinchilla rule: for a fixed budget, ≈20 tokens per parameter is optimal.
#
# Run:
#     python3 ch14_scaling.py

import math


def loss(compute):
    """A power law of the form L(C) = E + a·C^(−b). E is the irreducible minimum (the entropy of language).
    The coefficients are toy ones, chosen for a realistic curve shape."""
    E, a, b = 1.6, 60.0, 0.0907
    return E + a * math.pow(compute, -b)


print("1) Scaling law: more compute → lower loss (predictably):")
for e in [18, 19, 20, 21, 22, 23, 24]:
    C = math.pow(10.0, e)
    print(f"  compute 10^{e} FLOPs → loss ≈ {loss(C):.2f}")

# The Chinchilla rule: budget C ≈ 6·N·D, optimally D ≈ 20·N → C ≈ 120·N².
print("\n2) The Chinchilla rule (≈20 tokens per parameter) — how to split the budget:")
for flops in [1e19, 1e21, 1e23, 5.7e23, 1e25]:
    N = math.sqrt(flops / 120.0)   # optimal number of parameters
    D = 20.0 * N                   # optimal number of tokens
    print(f"  budget {flops:.1e} FLOPs → params ≈ {N:.1e}, tokens ≈ {D:.1e}")
print("\n(5.7e23 ≈ the Chinchilla budget: ~70 billion parameters, ~1.4 trillion tokens — it matches!)")
