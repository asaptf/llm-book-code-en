# Chapter 12. Why pre-training is "unsupervised": the text labels itself.
#
# From ordinary text, with no manual labeling at all, we get a sea of training
# examples "context → next token". Let's show it on characters (as in chapter 3).
#
# Run:
#     python3 ch12_training_pairs.py

text = "token"
chars = list(text)

print(f'From the text "{text}" we get training pairs (context → correct answer):')
count = 0
for i in range(1, len(chars)):
    context = "".join(chars[:i])   # everything to the left
    target = chars[i]              # the next character is the "answer"
    print(f'  "{context}"\t→  \'{target}\'')
    count += 1
print(f"\nOne word of {len(chars)} characters gave {count} training examples.")
print("No one labeled the data by hand — the \"correct answer\" was already in the text.")

# Scale: the number of examples ≈ the number of tokens in the corpus.
corpus_tokens = 1_000_000_000_000   # ~a trillion tokens (the order of a large model)
print(f"\nA corpus of {corpus_tokens} tokens → roughly that many training examples.")
print("This is why \"just text\" is enough: there are trillions of tokens of it on the internet.")
