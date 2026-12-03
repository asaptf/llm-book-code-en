# Chapter 24. A model stub, two tools, and an agent loop.
#
# How much do a pen and a notebook cost together? The price(item)
# tool looks up an item in the catalog, and calc(a+b) adds the two
# prices. Simple rules stand in for the LLM, so the example runs
# offline without an API key. The agent loop is real: the model
# writes a tool call as text, the program parses and runs it, and
# the result goes back into the conversation history.
#
# We try three catalogs. The first gives the correct price, the
# second gives an implausible price, and the third gives a price
# that looks plausible but is wrong.
#
# Run:
#     python3 ch24_agent.py


# Model stub
# Use the history to decide whether to call a tool or answer.
# Like a real model, the stub sees only the text in the history.
def model(history):
    def price(item):
        # Find the tool's most recent price for this item.
        for line in reversed(history):
            if line.startswith(f"RESULT price({item}) = "):
                value = line.split("=")[-1].strip()
                # Like Swift's Int(...).
                return int(value) if value.isdigit() else None
        return None

    pen = price("pen")
    if pen is None:
        return "CALL price(pen)"
    book = price("notebook")
    if book is None:
        return "CALL price(notebook)"
    # A notebook over 100 rubles looks suspicious. Ask again.
    if book > 100:
        return "CALL price(notebook)"
    if history and history[-1].startswith("RESULT calc("):
        return ("ANSWER: The pen and notebook cost "
                f"{history[-1].split('=')[-1].strip()} rubles.")
    return f"CALL calc({pen}+{book})"


# Tools
def calc(expr):
    return str(sum(int(p) for p in expr.split("+")))


# Agent loop
def run_agent(title, catalog):
    print(f"\n{title}")
    history = [
        "TASK: How much do a pen and a notebook cost together?"
    ]
    last_call = ""
    for step in range(1, 7):  # Guard 1: take at most 6 steps.
        reply = model(history)
        print(f"  Step {step}. {reply}")
        history.append(reply)
        if reply.startswith("ANSWER"):
            return
        if not reply.startswith("CALL "):
            print("  STOP: Unrecognized model response.")
            return
        call = reply[len("CALL "):]
        if call == last_call:  # Guard 2: catch repeated calls.
            print(f"  STOP: Repeated call to {call}. Ask a human.")
            return
        last_call = call
        name = call.split("(")[0]
        arg = call[len(name) + 1:-1]
        if name == "price":
            result = (str(catalog[arg]) if arg in catalog
                      else "unknown item")
        elif name == "calc":
            result = calc(arg)
        else:
            result = "unknown tool"
        line = f"RESULT {call} = {result}"
        print(f"         {line}")
        history.append(line)
    print("  STOP: Step limit reached.")


run_agent("1) Correct catalog prices",
          {"pen": 105, "notebook": 5})
run_agent("2) Notebook price in kopecks instead of rubles",
          {"pen": 105, "notebook": 500})
run_agent("3) Outdated notebook price",
          {"pen": 105, "notebook": 50})
