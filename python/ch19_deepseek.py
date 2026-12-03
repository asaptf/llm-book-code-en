# Chapter 19. Counting DeepSeek-V3's parameters.
#
# We use the same arithmetic as ch16_paramcount.py for a model
# with 671 billion parameters. The dimensions come from DeepSeek-V3's
# published config.json and technical report. We can count the
# parameters from the matrix shapes without downloading the weights.
#
# 1) How many parameters does the mixture of experts use per token?
#    How many does the whole model have?
# 2) How much memory do the weights need at different precisions?
# 3) How big is the KV cache with standard attention and with MLA?
#
# Run:
#     python3 ch19_deepseek.py

# DeepSeek-V3 configuration (config.json)
vocab = 129_280  # vocabulary size
d = 7168  # vector width (hidden_size)
layers = 61  # transformer layers
dense_layers = 3  # dense FFNs first, then MoE layers
dense_hidden = 18_432  # dense FFN width
expert_hidden = 2048  # one expert's FFN width
routed_experts = 256  # experts the router chooses from
shared_experts = 1  # shared expert used for every token
active_experts = 8  # routed experts used per token
heads = 128  # attention heads
q_rank = 1536  # compressed query width (MLA)
kv_rank = 512  # compressed key/value width (MLA)
head_dim = 128  # key/query and value width per head
rope_dim = 64  # RoPE dimensions per head

# Our mini-GPT from Chapter 16, for comparison.
mini_gpt = 814_848


def linear(in_dim, out_dim):  # no biases
    return in_dim * out_dim


def ffn(hidden):  # SwiGLU uses three matrices instead of two.
    return 3 * linear(d, hidden)


# MLA compresses both the query and the key/value pair.
attention = (
    linear(d, q_rank) + q_rank  # compress query and normalize
    # expand query across heads
    + linear(q_rank, heads * (head_dim + rope_dim))
    # compress key/value pair and normalize
    + linear(d, kv_rank + rope_dim) + kv_rank
    # expand keys and values
    + linear(kv_rank, heads * (head_dim + head_dim))
    + linear(heads * head_dim, d)  # output projection
)
norms = 2 * d  # two normalizations per layer

expert = ffn(expert_hidden)
# expert scores and load-balancing biases
router = linear(d, routed_experts) + routed_experts
moe_all = (routed_experts + shared_experts) * expert + router
moe_active = (active_experts + shared_experts) * expert + router
moe_layers = layers - dense_layers

# input token embeddings and output logits head
embeddings = 2 * vocab * d
common = (embeddings + layers * (attention + norms)
          + dense_layers * ffn(dense_hidden) + d)
total = common + moe_layers * moe_all
active = common + moe_layers * moe_active
# one input embedding row per token
per_token = active - vocab * d + d


def billions(n):
    return f"{n / 1e9:.1f}"


print("1) DeepSeek-V3 parameters:")
print(f"  MLA in one layer:       {attention}")
print(f"  One expert:             {expert}")
print(f"  One MoE layer:          {moe_all}"
      f" (all {routed_experts + shared_experts} experts)")
print(f"  Total:                  {billions(total)} billion")
print(f"  Active per token:       {billions(active)} billion"
      f" ({100 * active / total:.1f}%)")
print(f"  In total, that's {total // mini_gpt} times as many"
      " parameters as our mini-GPT in Chapter 16.")

print(f"\n2) Weight memory (all {billions(total)} billion"
      " parameters must fit):")
for name, nbytes in [("bf16", 2.0), ("fp8 ", 1.0), ("int4", 0.5)]:
    all_gb = total * nbytes / 1e9
    read = per_token * nbytes / 1e9
    print(f"  {name}: {all_gb:5.0f} GB of weights,"
          f" ≈ {read:4.1f} GB read per step for one request")

# The KV cache saves work by storing values for tokens already read.
# K and V for every head
mha_per_token = layers * 2 * heads * head_dim
# compressed vector and RoPE component
mla_per_token = layers * (kv_rank + rope_dim)
context = 128 * 1024  # 128K tokens of context


def gib(numbers):
    return f"{numbers * 2 / 1_073_741_824:.1f}"


print("\n3) KV cache per token, in bf16 values (2 bytes each):")
print(f"  Standard attention (128 each for K and V per head):"
      f" {mha_per_token}")
print(f"  MLA: {mla_per_token}"
      f" ({mha_per_token / mla_per_token:.0f}× smaller)")
print(f"  At {context} tokens: {gib(mha_per_token * context)} GiB"
      f" vs. {gib(mla_per_token * context)} GiB")
