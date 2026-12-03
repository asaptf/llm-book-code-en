# Chapter 5. Softmax, cross-entropy, and perplexity — in pure Python.
#
# We show the whole "output" mechanism of a language model on one prediction step:
# logits -> softmax -> probabilities -> loss -> perplexity.
#
# Run:
#     python3 ch05_softmax_loss.py

import math

# Logits — the "raw scores" a network would produce for four candidates.
# A list of pairs (not a dictionary), to make it clear the order matters on output.
logits = [("mat", 2.1), ("sofa", 0.8), ("table", -0.5), ("window", 0.1)]


def softmax(scores):
    """Turns logits into probabilities. We subtract the maximum for stability."""
    m = max(s for _, s in scores)
    exps = [(w, math.exp(s - m)) for w, s in scores]   # step 1: exponentiate
    Z = sum(e for _, e in exps)                        # normalizing sum
    return [(w, e / Z) for w, e in exps]               # step 2: divide by the sum


def rounded(x):
    """Round half away from zero, like Swift's .rounded() (Python's round() is banker's rounding)."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def f(x, d=3):
    return f"{x:.{d}f}"


probs = softmax(logits)

print("Probabilities after softmax (sum = 1):")
for w, p in sorted(probs, key=lambda pair: pair[1], reverse=True):
    bar = "█" * rounded(p * 30)
    print(f"  {w}\t{f(p)}  {bar}")
total = sum(p for _, p in probs)
print(f"  (sum check: {f(total)})")

# In the training text the word "mat" actually stood there — that's the correct answer.
true_token = "mat"
p_true = dict(probs)[true_token]
loss = -math.log(p_true)   # single-step cross-entropy
ppl = math.exp(loss)       # single-step perplexity

print(f"\nCorrect token: {true_token}")
print(f"Loss  -log(p): {f(loss)}")
print(f"Perplexity e^loss: {f(ppl, 2)}  (≈ between this many options the model wavers)")

p_table = dict(probs)["table"]
print(f"\nIf 'table' were correct: loss {f(-math.log(p_table))} — a much bigger penalty.")
