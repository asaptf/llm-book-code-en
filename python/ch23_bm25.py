# Chapter 23. BM25 retrieval, the first half of RAG, in pure Python.
#
# This example simplifies BM25.swift from swift-rag. We build an
# inverted index over five entries from a store guide and rank them
# with BM25. Of three queries, one finds the right entry. The other
# two miss even though the guide contains the answers. BM25 matches
# words literally: "notepad" and "notebook" are different terms.
# The results are deterministic.
#
# Run:
#     python3 ch23_bm25.py

import math

# Each chunk is one entry from the store guide.
chunks = [
    "Graph paper notebook, 48 sheets: 5 rubles.",
    "Music notebook, 24 sheets: 60 rubles.",
    "Blue ballpoint pen: 105 rubles.",
    "Store hours: nine AM to eight PM. Closed Sundays.",
    "Returns accepted within 14 days with a receipt.",
]

stopwords = {
    "a", "an", "the", "is", "are", "and", "in", "on", "with", "from",
    "for", "by", "to", "of", "how", "does", "can", "i",
}


def analyze(text):
    """Lowercase, tokenize, and drop short words and stopwords."""
    terms, cur = [], ""

    def emit():
        if len(cur) >= 2 and cur not in stopwords:
            terms.append(cur)

    for ch in text.lower():
        if ch.isalpha() or ch.isnumeric():
            cur += ch
        else:
            emit()
            cur = ""
    emit()
    return terms


# Index each term by chunk number and frequency within that chunk.
postings = {}
doc_len = []
for i, c in enumerate(chunks):
    terms = analyze(c)
    doc_len.append(len(terms))
    tf = {}
    for t in terms:
        tf[t] = tf.get(t, 0) + 1
    for t, n in tf.items():
        postings.setdefault(t, []).append((i, n))
avg_len = sum(doc_len) / len(chunks)


def search(query, k1=1.5, b=0.75):
    """Rank matching chunks by BM25 score."""
    N = len(chunks)
    scores = [0.0] * len(chunks)
    for term in set(analyze(query)):
        if term not in postings:
            continue
        lst = postings[term]
        df = len(lst)
        # Rare terms carry more weight.
        idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
        for doc, tf in lst:
            dl = doc_len[doc]
            # Adjust for chunk length.
            denom = tf + k1 * (1 - b + b * dl / avg_len)
            scores[doc] += idf * (tf * (k1 + 1)) / denom
    hits = [(doc, s) for doc, s in enumerate(scores) if s > 0]
    return sorted(hits, key=lambda hit: hit[1], reverse=True)


for query in [
    "how much does a graph paper notebook cost",
    "how much is a notepad",
    "can I return pens",
]:
    print(f'Query: "{query}"')
    print("  Query terms: " + ", ".join(sorted(set(analyze(query)))))
    hits = search(query)
    if not hits:
        print("  No matches")
    for doc, score in hits:
        print(f"  [{score:.3f}]  {chunks[doc]}")
    print()
