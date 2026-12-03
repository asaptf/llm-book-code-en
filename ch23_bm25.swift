// Chapter 23. BM25 retrieval, the first half of RAG, in pure Swift.
//
// This example simplifies BM25.swift from swift-rag. We build an
// inverted index over five entries from a store guide and rank them
// with BM25. Of three queries, one finds the right entry. The other
// two miss even though the guide contains the answers. BM25 matches
// words literally: "notepad" and "notebook" are different terms.
// The results are deterministic.
//
// Run:
//     swift ch23_bm25.swift

import Foundation

// Each chunk is one entry from the store guide.
let chunks = [
    "Graph paper notebook, 48 sheets: 5 rubles.",
    "Music notebook, 24 sheets: 60 rubles.",
    "Blue ballpoint pen: 105 rubles.",
    "Store hours: nine AM to eight PM. Closed Sundays.",
    "Returns accepted within 14 days with a receipt.",
]

let stopwords: Set<String> = [
    "a", "an", "the", "is", "are", "and", "in", "on", "with", "from",
    "for", "by", "to", "of", "how", "does", "can", "i",
]

// Lowercase, tokenize, and drop short words and stopwords.
func analyze(_ text: String) -> [String] {
    var terms: [String] = [], cur = ""
    func emit() {
        defer { cur = "" }
        if cur.count >= 2 && !stopwords.contains(cur) {
            terms.append(cur)
        }
    }
    for ch in text.lowercased() {
        if ch.isLetter || ch.isNumber {
            cur.append(ch)
        } else {
            emit()
        }
    }
    emit()
    return terms
}

// Index each term by chunk number and frequency within that chunk.
var postings: [String: [(doc: Int, tf: Int)]] = [:]
var docLen = [Int]()
for (i, c) in chunks.enumerated() {
    let terms = analyze(c)
    docLen.append(terms.count)
    var tf = [String: Int]()
    for t in terms { tf[t, default: 0] += 1 }
    for (t, n) in tf { postings[t, default: []].append((i, n)) }
}
let avgLen = Double(docLen.reduce(0, +)) / Double(chunks.count)

// Rank matching chunks by BM25 score.
func search(_ query: String, k1: Double = 1.5, b: Double = 0.75)
    -> [(doc: Int, score: Double)] {
    let N = Double(chunks.count)
    var scores = [Double](repeating: 0, count: chunks.count)
    for term in Set(analyze(query)) {
        guard let list = postings[term] else { continue }
        let df = Double(list.count)
        // Rare terms carry more weight.
        let idf = log(1.0 + (N - df + 0.5) / (df + 0.5))
        for p in list {
            let tf = Double(p.tf), dl = Double(docLen[p.doc])
            // Adjust for chunk length.
            let denom = tf + k1 * (1 - b + b * dl / avgLen)
            scores[p.doc] += idf * (tf * (k1 + 1)) / denom
        }
    }
    return scores.enumerated().filter { $0.element > 0 }
        .map { (doc: $0.offset, score: $0.element) }
        .sorted { $0.score > $1.score }
}

for query in [
    "how much does a graph paper notebook cost",
    "how much is a notepad",
    "can I return pens",
] {
    print("Query: \"\(query)\"")
    print("  Query terms: "
          + Set(analyze(query)).sorted().joined(separator: ", "))
    let hits = search(query)
    if hits.isEmpty { print("  No matches") }
    for hit in hits {
        print("  [\(String(format: "%.3f", hit.score))] ",
              chunks[hit.doc])
    }
    print()
}
