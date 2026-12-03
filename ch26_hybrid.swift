// Chapter 26. Why long contexts cost memory and how hybrids help.
//
// Standard attention stores a key and a value for every token in
// each layer (the KV cache from Chapters 18–20). The cache grows
// with context length. Linear layers, such as those in the Mamba
// family or those using linear attention, keep a fixed-size state.
// Each new token updates that state.
//
// We compare three toy models with 48 layers. One uses attention
// throughout. The hybrid uses attention every fourth layer and linear
// layers elsewhere. The third uses only linear layers. The sizes are
// roughly on the scale of open models from 2025. All we need is
// arithmetic.
//
// Run:
//     swift ch26_hybrid.swift

import Foundation

let layers = 48
// 8 KV heads × 128 values × (K and V) × 2 bytes
let kvBytesPerLayerPerToken = 8 * 128 * 2 * 2
// 16 heads × a 128×128 matrix × 2 bytes
let stateBytesPerLayer = 16 * 128 * 128 * 2

func gib(_ bytes: Double) -> String {
    String(format: "%10.2f", bytes / 1_073_741_824)
}

// Cache and state memory for a single sequence of n tokens.
func memory(tokens n: Int, attentionLayers: Int) -> Double {
    let linearLayers = layers - attentionLayers
    let cache = Double(n) * Double(attentionLayers)
        * Double(kvBytesPerLayerPerToken)
    let state = Double(linearLayers) * Double(stateBytesPerLayer)
    return cache + state
}

print("Toy model: \(layers) layers. Each attention layer caches",
      "\(kvBytesPerLayerPerToken / 1024) KiB per token.")
print("Each linear layer keeps \(stateBytesPerLayer / 1024) KiB",
      "of state at any context length.\n")
print("Cache and state memory for one sequence (GiB):")
print("       Tokens   All attention   3:1 hybrid      Linear only")
for n in [1_000, 32_000, 128_000, 1_000_000] {
    let label = String(format: "%13d", n)
    print(label + "      "
          + gib(memory(tokens: n, attentionLayers: layers))
          + "   "
          + gib(memory(tokens: n, attentionLayers: layers / 4))
          + "       " + gib(memory(tokens: n, attentionLayers: 0)))
}

// At each step, an attention layer reads every key and value in its
// cache up to the current position. A linear layer reads only its
// state. These counts exclude weights and state writes.
let n = 1_000_000
// 2 bytes per value
let attentionReads = n * kvBytesPerLayerPerToken / 2
let linearReads = stateBytesPerLayer / 2
print("\nValues read per layer per generation step",
      "with \(n) tokens of context:")
print("  Attention layer:  \(attentionReads) values")
print("  Linear layer:     \(linearReads) values")
