# Chapter 20. BM25 search — the core of RAG, in pure Python (no LLM).
#
# A simplified version of BM25.swift from swift-rag: we build an inverted index over chunks
# of text and rank them for a query with the classic BM25 formula. This is "retrieval"
# (search) — the first half of RAG. Fully deterministic.
#
# Run:
#     python3 ch20_bm25.py

import math

# A "corpus" of short chunks on different topics.
chunks = [
    "A bicycle is a two-wheeled vehicle propelled by pedals.",
    "Bees collect nectar from flowers and produce honey in their hives.",
    "A volcano erupts molten lava and ash from the earth's crust.",
    "A mountain bike has wide tires and shock absorbers for off-road.",
]

stopwords = {"a", "an", "the", "is", "and", "in", "on", "with", "from",
             "for", "by", "to", "of", "their", "its", "how", "do", "this"}


def analyze(text):
    """Analyzer: lowercase, split into words, drop short words and stopwords."""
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


# Build the inverted index: term -> [(chunk number, how many times it occurred)].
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
    """BM25 search."""
    N = len(chunks)
    scores = [0.0] * len(chunks)
    for term in set(analyze(query)):
        if term not in postings:
            continue
        lst = postings[term]
        df = len(lst)
        idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))   # a rare word matters more
        for doc, tf in lst:
            dl = doc_len[doc]
            denom = tf + k1 * (1 - b + b * dl / avg_len)    # length normalization
            scores[doc] += idf * (tf * (k1 + 1)) / denom
    hits = [(doc, s) for doc, s in enumerate(scores) if s > 0]
    return sorted(hits, key=lambda hit: hit[1], reverse=True)


query = "how do bees make honey"
words = ", ".join(f'"{t}"' for t in sorted(set(analyze(query))))
print(f'Query: "{query}"')
print(f"Relevant query words: [{words}]")
print("\nChunks ranked by BM25:")
for doc, score in search(query):
    print(f"  [{score:.3f}]  {chunks[doc]}")
