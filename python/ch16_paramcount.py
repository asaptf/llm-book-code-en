# Chapter 16. How many parameters our mini-GPT has — in pure Python.
#
# We count the trainable weights from the hyperparameters, following the structure of
# GPT.swift from the repository. It helps you get a feel for what a model's size is made of
# (and check the ~12·d²·N formula from chapter 11).
#
# Run:
#     python3 ch16_paramcount.py

# Default hyperparameters from Config.swift.
n_embd = 128
n_head = 4
n_layer = 4
block_size = 64
vocab_size = 65            # roughly this many unique characters in the Shakespeare sample
mlp_hidden = 4 * n_embd    # the classic ×4 FFN expansion


def linear(in_dim, out_dim, bias):
    """Linear layer: in_dim*out_dim weights + (optionally) out_dim biases."""
    return in_dim * out_dim + (out_dim if bias else 0)


layer_norm = 2 * n_embd   # trainable scale (γ) and shift (β)

# One transformer block (as in GPT.swift):
attn = 4 * linear(n_embd, n_embd, bias=False)   # Q, K, V and the output projection — no bias
mlp = linear(n_embd, mlp_hidden, bias=True) + linear(mlp_hidden, n_embd, bias=True)
block = layer_norm + attn + layer_norm + mlp    # ln1 + attention + ln2 + FFN

# The whole model:
token_emb = vocab_size * n_embd                  # token embedding table
pos_emb = block_size * n_embd                    # position embedding table
head = linear(n_embd, vocab_size, bias=False)    # projection to logits
total = token_emb + pos_emb + n_layer * block + layer_norm + head   # + final LayerNorm

print(f"Parameters of the mini-GPT (nEmbd={n_embd}, nLayer={n_layer}, nHead={n_head}, vocab={vocab_size}):")
print(f"  token embeddings   : {token_emb}")
print(f"  position embeddings: {pos_emb}")
print(f"  one block          : {block}  × {n_layer} layers = {n_layer * block}")
print(f"  final LayerNorm    : {layer_norm}")
print(f"  head (logits)      : {head}")
print("  ─────────────")
print(f"  TOTAL: {total}  (≈ {total / 1e6:.2f} million parameters)")
print("\nCompare: GPT-2 (small) — 124 million, GPT-3 — 175 billion. Ours is a toy, and that's good for learning.")
