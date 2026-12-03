// Chapter 22. Majority voting and the limits of reward training.
//
// 1) Self-consistency: ask the same question N times and take the
//    most frequent answer. Voting helps when the right answer is
//    the most common. It hurts when one wrong answer is more common.
// 2) pass@k: does at least one of k attempts solve the problem?
//    After reward training, the first attempt is more reliable,
//    but some rare solutions disappear.
//
// We use made-up probabilities and compute the results directly
// from formulas, without random sampling or a real model.
//
// Run:
//     swift ch22_voting.swift

import Foundation

// Compute the binomial coefficient C(n, k) as a Double.
func choose(_ n: Int, _ k: Int) -> Double {
    if k < 0 || k > n { return 0 }
    var r = 1.0
    for i in 0 ..< min(k, n - k) {
        r = r * Double(n - i) / Double(i + 1)
    }
    return r
}

// Probability that the right answer wins a vote over n answers.
// right is its probability, and wrong is the probability of the
// most common mistake. Every other answer occurs at most once.
func majorityAccuracy(right: Double, wrong: Double, n: Int)
    -> Double {
    let other = 1 - right - wrong
    var total = 0.0
    for c in 0 ... n {
        for w in 0 ... (n - c) {
            let o = n - c - w
            let p = choose(n, c) * choose(n - c, w)
                * pow(right, Double(c)) * pow(wrong, Double(w))
                * pow(other, Double(o))
            let top = max(c, w, o > 0 ? 1 : 0)  // winning vote count
            var tied = 0  // answers tied for first
            if c == top { tied += 1 }
            if w == top { tied += 1 }
            if top == 1 { tied += o }
            // break ties at random
            if c == top { total += p / Double(tied) }
        }
    }
    return total
}

let questions: [(name: String, right: Double, wrong: Double)] = [
    ("17×24: correct 408, common error 418", 0.60, 0.20),
    ("Hard problem, varied mistakes", 0.35, 0.15),
    ("Pen and notebook: correct 5, trap 10", 0.30, 0.55),
]
let votes = [1, 5, 25, 64]

print("1) Majority voting: probability the correct answer wins")
print("   " + "Answers:".padding(toLength: 38, withPad: " ",
                                 startingAt: 0)
      + votes.map { String(format: "%6d", $0) }.joined())
for q in questions {
    let row = votes.map {
        String(format: "%6.2f", majorityAccuracy(
            right: q.right, wrong: q.wrong, n: $0))
    }
    print("   " + q.name.padding(toLength: 38, withPad: " ",
                                 startingAt: 0) + row.joined())
}

// At least one of k independent attempts succeeds.
func passAtK(_ p: Double, _ k: Int) -> Double {
    1 - pow(1 - p, Double(k))
}

// Four problems. Before training, the model occasionally solves even
// the hardest ones. After reward training, familiar solutions become
// more reliable and rare ones almost disappear.
let base:  [Double] = [0.60, 0.20, 0.05, 0.02]
let tuned: [Double] = [0.97, 0.80, 0.01, 0.00]
let ks = [1, 4, 16, 64, 256]

func average(_ ps: [Double], _ k: Int) -> Double {
    ps.map { passAtK($0, k) }.reduce(0, +) / Double(ps.count)
}

print("\n2) pass@k: fraction of problems solved within k attempts")
print("   Attempts (k):      "
      + ks.map { String(format: "%6d", $0) }.joined())
print("   Before training:   "
      + ks.map {
          String(format: "%6.2f", average(base, $0))
      }.joined())
print("   After training:    "
      + ks.map {
          String(format: "%6.2f", average(tuned, $0))
      }.joined())
