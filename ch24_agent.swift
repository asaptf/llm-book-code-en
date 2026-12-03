// Chapter 24. A model stub, two tools, and an agent loop.
//
// How much do a pen and a notebook cost together? The price(item)
// tool looks up an item in the catalog, and calc(a+b) adds the two
// prices. Simple rules stand in for the LLM, so the example runs
// offline without an API key. The agent loop is real: the model
// writes a tool call as text, the program parses and runs it, and
// the result goes back into the conversation history.
//
// We try three catalogs. The first gives the correct price, the
// second gives an implausible price, and the third gives a price
// that looks plausible but is wrong.
//
// Run:
//     swift ch24_agent.swift

import Foundation

// Model stub
// Use the history to decide whether to call a tool or answer.
// Like a real model, the stub sees only the text in the history.
func model(_ history: [String]) -> String {
    func price(_ item: String) -> Int? {
        // Find the tool's most recent price for this item.
        for line in history.reversed()
            where line.hasPrefix("RESULT price(\(item)) = ") {
            return Int(line.split(separator: "=").last!
                .trimmingCharacters(in: .whitespaces))
        }
        return nil
    }
    guard let pen = price("pen") else { return "CALL price(pen)" }
    guard let book = price("notebook") else {
        return "CALL price(notebook)"
    }
    // A notebook over 100 rubles looks suspicious. Ask again.
    if book > 100 { return "CALL price(notebook)" }
    if let sum = history.last, sum.hasPrefix("RESULT calc(") {
        return "ANSWER: The pen and notebook cost "
            + sum.split(separator: "=").last!
                .trimmingCharacters(in: .whitespaces)
            + " rubles."
    }
    return "CALL calc(\(pen)+\(book))"
}

// Tools
func calc(_ expr: String) -> String {
    let parts = expr.split(separator: "+").compactMap { Int($0) }
    return String(parts.reduce(0, +))
}

// Agent loop
func runAgent(title: String, catalog: [String: Int]) {
    print("\n\(title)")
    var history = [
        "TASK: How much do a pen and a notebook cost together?"
    ]
    var lastCall = ""
    for step in 1 ... 6 {  // Guard 1: take at most 6 steps.
        let reply = model(history)
        print("  Step \(step). \(reply)")
        history.append(reply)
        if reply.hasPrefix("ANSWER") { return }
        guard reply.hasPrefix("CALL ") else {
            print("  STOP: Unrecognized model response.")
            return
        }
        let call = String(reply.dropFirst("CALL ".count))
        if call == lastCall {  // Guard 2: catch repeated calls.
            print("  STOP: Repeated call to \(call). Ask a human.")
            return
        }
        lastCall = call
        let name = String(call.prefix { $0 != "(" })
        let arg = String(call.dropFirst(name.count + 1).dropLast())
        let result: String
        switch name {
        case "price":
            result = catalog[arg].map(String.init) ?? "unknown item"
        case "calc":  result = calc(arg)
        default:      result = "unknown tool"
        }
        let line = "RESULT \(call) = \(result)"
        print("         \(line)")
        history.append(line)
    }
    print("  STOP: Step limit reached.")
}

runAgent(title: "1) Correct catalog prices",
         catalog: ["pen": 105, "notebook": 5])
runAgent(title: "2) Notebook price in kopecks instead of rubles",
         catalog: ["pen": 105, "notebook": 500])
runAgent(title: "3) Outdated notebook price",
         catalog: ["pen": 105, "notebook": 50])
