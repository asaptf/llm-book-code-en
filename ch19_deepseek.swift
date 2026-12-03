// Chapter 19. Counting DeepSeek-V3's parameters.
//
// We use the same arithmetic as ch16_paramcount.swift for a model
// with 671 billion parameters. The dimensions come from DeepSeek-V3's
// published config.json and technical report. We can count the
// parameters from the matrix shapes without downloading the weights.
//
// 1) How many parameters does the mixture of experts use per token?
//    How many does the whole model have?
// 2) How much memory do the weights need at different precisions?
// 3) How big is the KV cache with standard attention and with MLA?
//
// Run:
//     swift ch19_deepseek.swift

import Foundation

// DeepSeek-V3 configuration (config.json)
let vocab = 129_280  // vocabulary size
let d = 7168  // vector width (hidden_size)
let layers = 61  // transformer layers
let denseLayers = 3  // dense FFNs first, then MoE layers
let denseHidden = 18_432  // dense FFN width
let expertHidden = 2048  // one expert's FFN width
let routedExperts = 256  // experts the router chooses from
let sharedExperts = 1  // shared expert used for every token
let activeExperts = 8  // routed experts used per token
let heads = 128  // attention heads
let qRank = 1536  // compressed query width (MLA)
let kvRank = 512  // compressed key/value width (MLA)
let headDim = 128  // key/query and value width per head
let ropeDim = 64  // RoPE dimensions per head

// Our mini-GPT from Chapter 16, for comparison.
let miniGPT = 814_848

// no biases
func linear(_ inDim: Int, _ outDim: Int) -> Int { inDim * outDim }
// SwiGLU uses three matrices instead of two.
func ffn(_ hidden: Int) -> Int { 3 * linear(d, hidden) }

// MLA compresses both the query and the key/value pair.
let attention =
    linear(d, qRank) + qRank +  // compress query and normalize
    // expand query across heads
    linear(qRank, heads * (headDim + ropeDim)) +
    // compress key/value pair and normalize
    linear(d, kvRank + ropeDim) + kvRank +
    // expand keys and values
    linear(kvRank, heads * (headDim + headDim)) +
    linear(heads * headDim, d)  // output projection
let norms = 2 * d  // two normalizations per layer

let expert = ffn(expertHidden)
// expert scores and load-balancing biases
let router = linear(d, routedExperts) + routedExperts
let moeAll = (routedExperts + sharedExperts) * expert + router
let moeActive = (activeExperts + sharedExperts) * expert + router
let moeLayers = layers - denseLayers

// input token embeddings and output logits head
let embeddings = 2 * vocab * d
let common = embeddings + layers * (attention + norms)
    + denseLayers * ffn(denseHidden) + d
let total = common + moeLayers * moeAll
let active = common + moeLayers * moeActive
// one input embedding row per token
let perToken = active - vocab * d + d

func billions(_ n: Int) -> String {
    String(format: "%.1f", Double(n) / 1e9)
}

print("1) DeepSeek-V3 parameters:")
print("  MLA in one layer:       \(attention)")
print("  One expert:             \(expert)")
print("  One MoE layer:          \(moeAll)",
      "(all \(routedExperts + sharedExperts) experts)")
print("  Total:                  \(billions(total)) billion")
print("  Active per token:       \(billions(active)) billion",
      String(format: "(%.1f%%)",
             100 * Double(active) / Double(total)))
print("  In total, that's \(total / miniGPT) times as many",
      "parameters as our mini-GPT in Chapter 16.")

print("\n2) Weight memory (all \(billions(total)) billion",
      "parameters must fit):")
for (name, bytes) in [("bf16", 2.0), ("fp8 ", 1.0), ("int4", 0.5)] {
    let all = Double(total) * bytes / 1e9
    let read = Double(perToken) * bytes / 1e9
    print("  \(name): \(String(format: "%5.0f", all)) GB of weights,",
          "≈ \(String(format: "%4.1f", read)) GB read per step",
          "for one request")
}

// The KV cache saves work by storing values for tokens already read.
// K and V for every head
let mhaPerToken = layers * 2 * heads * headDim
// compressed vector and RoPE component
let mlaPerToken = layers * (kvRank + ropeDim)
let context = 128 * 1024  // 128K tokens of context
func gib(_ numbers: Int) -> String {
    String(format: "%.1f", Double(numbers * 2) / 1_073_741_824)
}

print("\n3) KV cache per token, in bf16 values (2 bytes each):")
print("  Standard attention (128 each for K and V per head):",
      mhaPerToken)
print("  MLA: \(mlaPerToken)",
      String(format: "(%.0f× smaller)",
             Double(mhaPerToken) / Double(mlaPerToken)))
print("  At \(context) tokens: \(gib(mhaPerToken * context)) GiB",
      "vs. \(gib(mlaPerToken * context)) GiB")
