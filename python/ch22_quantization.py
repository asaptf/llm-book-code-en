# Chapter 22. Quantization: how much memory the weights take at different precisions.
#
# One of the keys to the future is running LLMs "on the device". The main technique is
# quantization: store the weights not in 32/16 bits but in 8 or 4. Let's calculate the savings.
# Pure arithmetic.
#
# Run:
#     python3 ch22_quantization.py

params = 7_000_000_000   # 7 billion parameters — a typical "small" open model

formats = [
    ("fp32 (full precision) ", 32),
    ("fp16 (typical for GPU)", 16),
    ("int8 (quantized)      ", 8),
    ("int4 (aggressive)     ", 4),
]

gib = 1_073_741_824.0   # bytes in one gigabyte (2^30)
print(f"Memory for the weights of a {params // 1_000_000_000}-billion-parameter model:")
for name, bits in formats:
    size = params * bits / 8.0   # bits → bytes
    print(f"  {name}: {size / gib:5.1f} GB")

print("""
int4 shrinks the model 8-fold versus fp32 — and a 7B model fits into a laptop's memory.
Quality dips slightly, but usually tolerably. This is the road to LLMs "on the device"
(Apple Silicon + MLX, llama.cpp, etc. — see "Why Swift" in the Introduction).""")
