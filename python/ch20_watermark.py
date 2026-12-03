# Chapter 20. Adding and detecting a watermark during sampling.
#
# Kirchenbauer et al. (2023) use a secret key and the previous token
# to split the vocabulary into green and red tokens. Adding δ to the
# green logits before softmax makes green tokens more likely. A
# detector with the same key counts them. About half the tokens in
# unmarked text are green. Watermarked text usually has more.
#
# Our toy model generates a logit for each pair of token IDs. Only
# the IDs matter. The paper puts exactly half the vocabulary on the
# green list. Here a keyed coin flip for each token makes about half
# of them green. The example runs offline and is reproducible.
#
# Run:
#     python3 ch20_watermark.py

import math

M64 = (1 << 64) - 1


def mix(x):
    """Mix the bits with the SplitMix64 finalizer."""
    z = (x + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def unit(x):
    return (mix(x) >> 11) / 9_007_199_254_740_992.0   # [0, 1)


def pair(a, b, salt):
    return ((a * 1_000_003) & M64) ^ ((b * 0x9E3779B1) & M64) ^ salt


vocab = 1000  # vocabulary size
delta = 2.0  # boost for green logits
key = 2023  # secret watermark key


def is_green(prev, token):
    """The key picks a color for each previous/current token pair."""
    return (mix(pair(prev, token, key)) & 1) == 1


def logits(prev, confident):
    """In confident mode, one token has a huge logit in each context.
    Think of "mat" after "The cat sat on the".
    """
    favorite = mix((prev + 777) & M64) % vocab
    out = []
    for i in range(vocab):
        z = 4.0 * unit(pair(prev, i, 0xABCDEF))
        if confident and i == favorite:
            z += 12.0
        out.append(z)
    return out


class Rng:
    def __init__(self, state):
        self.state = state

    def next(self):
        self.state = (self.state + 1) & M64
        return unit(self.state)


def generate(length, watermark, confident, seed):
    rng = Rng(seed)
    tokens = [0]  # start-of-text token
    for _ in range(length):
        prev = tokens[-1]
        z = logits(prev, confident)
        if watermark:
            for i in range(vocab):
                if is_green(prev, i):
                    z[i] += delta
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = 0.0
        for v in e:
            s += v
        r = rng.next() * s  # random point on an interval of length s
        cumulative = 0.0
        pick = vocab - 1
        for i in range(vocab):
            cumulative += e[i]
            if r < cumulative:
                pick = i
                break
        tokens.append(pick)
    return tokens


def paraphrase(tokens, share, seed):
    """Replace each token with a random one with probability share."""
    rng = Rng(seed)
    out = []
    for t, tok in enumerate(tokens):
        if t > 0 and rng.next() < share:
            out.append(int(rng.next() * vocab))
        else:
            out.append(tok)
    return out


def detect(tokens):
    """Count green tokens and compare with the expected half."""
    green = sum(1 for t in range(1, len(tokens))
                if is_green(tokens[t - 1], tokens[t]))
    n = len(tokens) - 1
    z = (green - 0.5 * n) / (0.5 * math.sqrt(n))
    return n, green, z


samples = [
    (generate(200, True, False, 1), "watermarked"),
    (generate(25, False, False, 2), "unmarked"),
    (generate(25, True, False, 3),
     "watermarked, short sample"),
    (paraphrase(generate(200, True, False, 4), 0.3, 40),
     "watermarked, 30% of tokens replaced"),
    (generate(200, False, False, 5), "unmarked"),
    (generate(200, True, True, 6),
     "watermarked, model usually confident"),
]

print("Which of the six samples are watermarked? Threshold: z > 4.\n")
print(" Sample    Tokens    Green    Unmarked mean"
      "              z   Verdict")
for k, (tokens, _) in enumerate(samples):
    n, green, z = detect(tokens)
    verdict = "detected" if z > 4 else "undetected"
    print(f"  {k + 1:5d}  {n:8d}  {green:7d}  {0.5 * n:15.1f}"
          f"  {z:13.1f}   " + verdict)
print("\nAnswers:")
for k, (_, answer) in enumerate(samples):
    print(f"  {k + 1} — {answer}")
