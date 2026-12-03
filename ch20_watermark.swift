// Chapter 20. Adding and detecting a watermark during sampling.
//
// Kirchenbauer et al. (2023) use a secret key and the previous token
// to split the vocabulary into green and red tokens. Adding δ to the
// green logits before softmax makes green tokens more likely. A
// detector with the same key counts them. About half the tokens in
// unmarked text are green. Watermarked text usually has more.
//
// Our toy model generates a logit for each pair of token IDs. Only
// the IDs matter. The paper puts exactly half the vocabulary on the
// green list. Here a keyed coin flip for each token makes about half
// of them green. The example runs offline and is reproducible.
//
// Run:
//     swift ch20_watermark.swift

import Foundation

// Mix the bits with the SplitMix64 finalizer.
func mix(_ x: UInt64) -> UInt64 {
    var z = x &+ 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
    return z ^ (z >> 31)
}
func unit(_ x: UInt64) -> Double {
    Double(mix(x) >> 11) / 9_007_199_254_740_992.0  // [0, 1)
}
func pair(_ a: Int, _ b: Int, _ salt: UInt64) -> UInt64 {
    (UInt64(a) &* 1_000_003) ^ (UInt64(b) &* 0x9E3779B1) ^ salt
}

let vocab = 1000  // vocabulary size
let delta = 2.0  // boost for green logits
let key: UInt64 = 2023  // secret watermark key

// The key picks a color for each previous/current token pair.
func isGreen(prev: Int, token: Int) -> Bool {
    (mix(pair(prev, token, key)) & 1) == 1
}

// In confident mode, one token has a huge logit in each context.
// Think of "mat" after "The cat sat on the".
func logits(prev: Int, confident: Bool) -> [Double] {
    let favorite = Int(mix(UInt64(prev) &+ 777) % UInt64(vocab))
    return (0 ..< vocab).map { i in
        var z = 4.0 * unit(pair(prev, i, 0xABCDEF))
        if confident && i == favorite { z += 12.0 }
        return z
    }
}

struct Rng {
    var state: UInt64
    mutating func next() -> Double { state &+= 1; return unit(state) }
}

func generate(length: Int, watermark: Bool,
              confident: Bool, seed: UInt64) -> [Int] {
    var rng = Rng(state: seed)
    var tokens = [0]  // start-of-text token
    for _ in 0 ..< length {
        let prev = tokens.last!
        var z = logits(prev: prev, confident: confident)
        if watermark {
            for i in 0 ..< vocab where isGreen(prev: prev, token: i) {
                z[i] += delta
            }
        }
        let m = z.max()!
        let e = z.map { exp($0 - m) }
        let s = e.reduce(0, +)
        // random point on an interval of length s
        let r = rng.next() * s
        var cumulative = 0.0
        var pick = vocab - 1
        for i in 0 ..< vocab {
            cumulative += e[i]
            if r < cumulative { pick = i; break }
        }
        tokens.append(pick)
    }
    return tokens
}

// Replace each token with a random one with probability share.
func paraphrase(_ tokens: [Int], share: Double,
                seed: UInt64) -> [Int] {
    var rng = Rng(state: seed)
    return tokens.enumerated().map { (t, tok) in
        if t > 0 && rng.next() < share {
            return Int(rng.next() * Double(vocab))
        }
        return tok
    }
}

// Count green tokens and compare with the expected half.
func detect(_ tokens: [Int]) -> (scored: Int, green: Int, z: Double) {
    var green = 0
    for t in 1 ..< tokens.count
        where isGreen(prev: tokens[t - 1], token: tokens[t]) {
        green += 1
    }
    let n = Double(tokens.count - 1)
    let z = (Double(green) - 0.5 * n) / (0.5 * n.squareRoot())
    return (tokens.count - 1, green, z)
}

let samples: [(tokens: [Int], answer: String)] = [
    (generate(length: 200, watermark: true,
              confident: false, seed: 1),
     "watermarked"),
    (generate(length: 25, watermark: false,
              confident: false, seed: 2),
     "unmarked"),
    (generate(length: 25, watermark: true,
              confident: false, seed: 3),
     "watermarked, short sample"),
    (paraphrase(generate(length: 200, watermark: true,
                         confident: false, seed: 4),
                share: 0.3, seed: 40),
     "watermarked, 30% of tokens replaced"),
    (generate(length: 200, watermark: false,
              confident: false, seed: 5),
     "unmarked"),
    (generate(length: 200, watermark: true,
              confident: true, seed: 6),
     "watermarked, model usually confident"),
]

print("Which of the six samples are watermarked? Threshold: z > 4.\n")
print(" Sample    Tokens    Green    Unmarked mean"
      + "              z   Verdict")
for (k, s) in samples.enumerated() {
    let d = detect(s.tokens)
    let verdict = d.z > 4 ? "detected" : "undetected"
    print(String(format: "  %5d  %8d  %7d  %15.1f  %13.1f   ",
                 k + 1, d.scored, d.green, 0.5 * Double(d.scored),
                 d.z) + verdict)
}
print("\nAnswers:")
for (k, s) in samples.enumerated() {
    print("  \(k + 1) — \(s.answer)")
}
