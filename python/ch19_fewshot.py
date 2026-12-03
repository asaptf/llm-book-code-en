# Chapter 19. Building a few-shot prompt — in pure Python.
#
# "In-context learning" (few-shot): we do NOT fine-tune the model, we simply put
# a few "input → answer" examples into the prompt. The model continues the pattern on a new
# input. Let's show how such a prompt is assembled from parts.
#
# Run:
#     python3 ch19_fewshot.py

task = "Determine the sentiment of the review: positive or negative."
shots = [   # pairs (input, answer)
    ("Great movie, highly recommend!", "positive"),
    ("Boring, left halfway through.", "negative"),
    ("Best purchase of the year.", "positive"),
]
query = "Waste of money, don't buy it."


def build_few_shot(task, shots, query):
    p = task + "\n\n"
    for inp, out in shots:
        p += f"Review: {inp}\nSentiment: {out}\n\n"   # sample examples
    p += f"Review: {query}\nSentiment:"               # the model will continue RIGHT here
    return p


print("The prompt that actually goes to the model:")
print("-" * 52)
print(build_few_shot(task, shots, query))
print(" ⟵ here the model will write \"negative\", following the pattern")
print("-" * 52)
print("No fine-tuning: the examples in the prompt set a template, and next-token")
print("prediction naturally continues it with the correct answer.")
