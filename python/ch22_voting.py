# Chapter 22. Majority voting and the limits of reward training.
#
# 1) Self-consistency: ask the same question N times and take the
#    most frequent answer. Voting helps when the right answer is
#    the most common. It hurts when one wrong answer is more common.
# 2) pass@k: does at least one of k attempts solve the problem?
#    After reward training, the first attempt is more reliable,
#    but some rare solutions disappear.
#
# We use made-up probabilities and compute the results directly
# from formulas, without random sampling or a real model.
#
# Run:
#     python3 ch22_voting.py


def choose(n, k):
    # Compute C(n, k) as a float, as in the Swift version.
    if k < 0 or k > n:
        return 0.0
    r = 1.0
    for i in range(min(k, n - k)):
        r = r * float(n - i) / float(i + 1)
    return r


def majority_accuracy(right, wrong, n):
    # Probability that the right answer wins a vote over n answers.
    # right is its probability, and wrong is the probability of the
    # most common mistake. Every other answer occurs at most once.
    other = 1 - right - wrong
    total = 0.0
    for c in range(n + 1):
        for w in range(n - c + 1):
            o = n - c - w
            p = (choose(n, c) * choose(n - c, w)
                 * right ** float(c) * wrong ** float(w)
                 * other ** float(o))
            top = max(c, w, 1 if o > 0 else 0)  # winning vote count
            tied = 0  # answers tied for first
            if c == top:
                tied += 1
            if w == top:
                tied += 1
            if top == 1:
                tied += o
            if c == top:
                total += p / float(tied)  # break ties at random
    return total


questions = [
    ("17×24: correct 408, common error 418", 0.60, 0.20),
    ("Hard problem, varied mistakes", 0.35, 0.15),
    ("Pen and notebook: correct 5, trap 10", 0.30, 0.55),
]
votes = [1, 5, 25, 64]

print("1) Majority voting: probability the correct answer wins")
print("   " + "Answers:".ljust(38)
      + "".join(f"{v:6d}" for v in votes))
for name, right, wrong in questions:
    row = "".join(f"{majority_accuracy(right, wrong, n):6.2f}"
                  for n in votes)
    print("   " + name.ljust(38) + row)


def pass_at_k(p, k):
    # At least one of k independent attempts succeeds.
    return 1 - (1 - p) ** float(k)


# Four problems. Before training, the model occasionally solves even
# the hardest ones. After reward training, familiar solutions become
# more reliable and rare ones almost disappear.
base = [0.60, 0.20, 0.05, 0.02]
tuned = [0.97, 0.80, 0.01, 0.00]
ks = [1, 4, 16, 64, 256]


def average(ps, k):
    s = 0.0
    for p in ps:
        s += pass_at_k(p, k)
    return s / float(len(ps))


print("\n2) pass@k: fraction of problems solved within k attempts")
print("   Attempts (k):      "
      + "".join(f"{k:6d}" for k in ks))
print("   Before training:   "
      + "".join(f"{average(base, k):6.2f}" for k in ks))
print("   After training:    "
      + "".join(f"{average(tuned, k):6.2f}" for k in ks))
