# Chapter 13. The chat template — in pure Python.
#
# After fine-tuning, the model expects input in a special format: turns are wrapped in
# special tokens (from chapter 3), from which the model understands whose turn it is and
# where the answer ends. Let's show the popular ChatML format.
#
# Run:
#     python3 ch13_chat_template.py

chat = [
    {"role": "system", "content": "You are a polite assistant."},   # role: system | user | assistant
    {"role": "user", "content": "Capital of France?"},
    {"role": "assistant", "content": "Paris."},
    {"role": "user", "content": "And Italy's?"},
]


def apply_chat_template(messages):
    """Glue the turns into a single string with special tokens."""
    s = ""
    for m in messages:
        s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    s += "<|im_start|>assistant\n"   # the invitation: "now it's your turn, assistant"
    return s


print("What the model actually receives (not just \"And Italy's?\"):")
print("-" * 50)
print(apply_chat_template(chat), end="")
print("-" * 50)
print("Next the model continues the text after the last <|im_start|>assistant —")
print("and we show that continuation to the user as the \"answer\".")
