# Chapter 4. Cosine similarity of embeddings — in pure Python.
#
# No ML libraries: we set toy vectors by hand and see who resembles whom.
# The goal — to see that "closeness of meaning" = "closeness of vector directions".
#
# Run:
#     python3 ch04_similarity.py

import math

# Toy 3-dimensional embeddings. In reality there are hundreds/thousands and they're learned.
# Here we "played the role of training" ourselves: animals have a large 1st coordinate,
# construction words a large 3rd.
emb = {
    "cat":      [0.9, 0.1, 0.0],
    "kitten":   [0.8, 0.2, 0.0],
    "dog":      [0.7, 0.1, 0.1],
    "puppy":    [0.6, 0.2, 0.1],
    "concrete": [0.0, 0.1, 0.9],
    "brick":    [0.1, 0.0, 0.8],
}


def cos_sim(a, b):
    """Cosine of the angle between vectors: a·b / (|a|·|b|). Range [-1, 1]."""
    dot = sum(x * y for x, y in zip(a, b))    # dot product
    na = math.sqrt(sum(x * x for x in a))     # length (norm) of vector a
    nb = math.sqrt(sum(x * x for x in b))     # length (norm) of vector b
    return dot / (na * nb)


def nearest(word):
    """Finds the most similar word (other than itself)."""
    others = [(w, cos_sim(emb[word], v)) for w, v in emb.items() if w != word]
    return max(others, key=lambda pair: pair[1])


def f(x):
    return f"{x:.3f}"


print("Pairwise similarity (1.0 = same direction, 0 = unrelated):")
print(f"  cat ↔ kitten    : {f(cos_sim(emb['cat'], emb['kitten']))}")
print(f"  cat ↔ dog       : {f(cos_sim(emb['cat'], emb['dog']))}")
print(f"  cat ↔ concrete  : {f(cos_sim(emb['cat'], emb['concrete']))}")
print(f"  concrete ↔ brick: {f(cos_sim(emb['concrete'], emb['brick']))}")
print("\nNearest neighbor of each word:")
for w in sorted(emb):
    best, score = nearest(w)
    print(f"  {w} → {best} ({f(score)})")
