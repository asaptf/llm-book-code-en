# Chapter 26. Why long contexts cost memory and how hybrids help.
#
# Standard attention stores a key and a value for every token in
# each layer (the KV cache from Chapters 18–20). The cache grows
# with context length. Linear layers, such as those in the Mamba
# family or those using linear attention, keep a fixed-size state.
# Each new token updates that state.
#
# We compare three toy models with 48 layers. One uses attention
# throughout. The hybrid uses attention every fourth layer and linear
# layers elsewhere. The third uses only linear layers. The sizes are
# roughly on the scale of open models from 2025. All we need is
# arithmetic.
#
# Run:
#     python3 ch26_hybrid.py

layers = 48
# 8 KV heads × 128 values × (K and V) × 2 bytes
kv_bytes_per_layer_per_token = 8 * 128 * 2 * 2
# 16 heads × a 128×128 matrix × 2 bytes
state_bytes_per_layer = 16 * 128 * 128 * 2


def gib(b):
    return f"{b / 1_073_741_824:10.2f}"


def memory(n, attention_layers):
    """Cache and state memory for a single sequence of n tokens."""
    linear_layers = layers - attention_layers
    cache = n * attention_layers * kv_bytes_per_layer_per_token
    state = linear_layers * state_bytes_per_layer
    return float(cache + state)


print(f"Toy model: {layers} layers. Each attention layer caches"
      f" {kv_bytes_per_layer_per_token // 1024} KiB per token.")
print(f"Each linear layer keeps {state_bytes_per_layer // 1024} KiB"
      " of state at any context length.\n")
print("Cache and state memory for one sequence (GiB):")
print("       Tokens   All attention   3:1 hybrid      Linear only")
for n in [1_000, 32_000, 128_000, 1_000_000]:
    print(f"{n:13d}" + "      " + gib(memory(n, layers))
          + "   " + gib(memory(n, layers // 4))
          + "       " + gib(memory(n, 0)))

# At each step, an attention layer reads every key and value in its
# cache up to the current position. A linear layer reads only its
# state. These counts exclude weights and state writes.
n = 1_000_000
# 2 bytes per value
attention_reads = n * kv_bytes_per_layer_per_token // 2
linear_reads = state_bytes_per_layer // 2
print(f"\nValues read per layer per generation step"
      f" with {n} tokens of context:")
print(f"  Attention layer:  {attention_reads} values")
print(f"  Linear layer:     {linear_reads} values")
