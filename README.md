<p align="center"><img src="images/cover.png" width="280" alt="Cover of How LLMs Work, Edition 2.0"></p>

<h1 align="center">How LLMs Work</h1>

<p align="center"><b>Code for the book</b> by Andrey Sapunov · Edition 2.0</p>

<p align="center"><a href="https://github.com/asaptf/llm-book-code-ru">Русский</a> · <b>English</b> · <a href="https://github.com/asaptf/llm-book-code-es">Español</a></p>

<p align="center"><a href="https://www.amazon.com/dp/B0H7BPJLHC"><b>Get the book on Amazon</b></a></p>

Examples from "How LLMs Work: From Tokens to Reasoning Models and Agents", the English edition, [available on Amazon](https://www.amazon.com/dp/B0H7BPJLHC). Comments and program output are in English.

This repository contains the small, self-contained code listings from the book — runnable Swift examples that illustrate each chapter's ideas. The full mini-GPT model and the RAG project live in a separate repository: [github.com/asaptf/swift-language-models](https://github.com/asaptf/swift-language-models). The Russian-edition listings are at [github.com/asaptf/llm-book-code-ru](https://github.com/asaptf/llm-book-code-ru).

---

## What's inside

Each example illustrates one idea in a **self-contained Swift file**. You can read it from top to bottom and run it with one command.

First-edition examples keep their filenames so existing links still work. The chapter numbers changed after Chapter 17 in the second edition, so the table lists both editions.

| File | Chapter (2nd ed.) | Chapter (1st ed.) | What it shows |
|---|---|---|---|
| [`ch03_tokenize.swift`](ch03_tokenize.swift) | 3 | 3 | Tokenization from scratch (character-level) |
| [`ch04_similarity.swift`](ch04_similarity.swift) | 4 | 4 | Cosine similarity of embeddings |
| [`ch05_softmax_loss.swift`](ch05_softmax_loss.swift) | 5 | 5 | Softmax, cross-entropy, and perplexity |
| [`ch06_forward.swift`](ch06_forward.swift) | 6 | 6 | The forward pass of a tiny neural network |
| [`ch07_gradient_descent.swift`](ch07_gradient_descent.swift) | 7 | 7 | Gradient descent, live |
| [`ch08_attention.swift`](ch08_attention.swift) | 8 | 8 | Self-attention with a causal mask |
| [`ch09_ffn.swift`](ch09_ffn.swift) | 9 | 9 | The transformer's feed-forward network (FFN) |
| [`ch10_positional.swift`](ch10_positional.swift) | 10 | 10 | Sinusoidal positional encoding |
| [`ch11_block.swift`](ch11_block.swift) | 11 | 11 | A full transformer block (pre-LN + residuals) |
| [`ch12_training_pairs.swift`](ch12_training_pairs.swift) | 12 | 12 | Why pretraining is "unsupervised" |
| [`ch13_chat_template.swift`](ch13_chat_template.swift) | 13 | 13 | The chat template |
| [`ch14_scaling.swift`](ch14_scaling.swift) | 14 | 14 | Scaling laws and the Chinchilla rule |
| [`ch15_corpus_demo.swift`](ch15_corpus_demo.swift) | 15 | 15 | The data & tokenizer logic from mini-gpt |
| [`ch16_paramcount.swift`](ch16_paramcount.swift) | 16 | 16 | Counting the parameters of a mini-GPT |
| [`ch17_generate.swift`](ch17_generate.swift) | 17 | 17 | Autoregressive generation (toy bigram) |
| [`ch18_gpu.swift`](ch18_gpu.swift) | 18 | — | CPU and GPU matrix multiplication and memory bandwidth |
| [`ch19_deepseek.swift`](ch19_deepseek.swift) | 19 | — | Counting parameters, weight memory, and KV cache size from the DeepSeek-V3 configuration |
| [`ch18_sampling.swift`](ch18_sampling.swift) | 20 | 18 | Sampling: temperature, top-k, top-p |
| [`ch20_watermark.swift`](ch20_watermark.swift) | 20 | — | Adding and detecting a watermark during token sampling |
| [`ch19_fewshot.swift`](ch19_fewshot.swift) | 21 | 19 | Assembling a few-shot prompt |
| [`ch22_voting.swift`](ch22_voting.swift) | 22 | — | Majority voting and the limits of reward training |
| [`ch23_bm25.swift`](ch23_bm25.swift) | 23 | — | Why BM25 finds exact terms and misses synonyms |
| [`ch24_agent.swift`](ch24_agent.swift) | 24 | — | An agent loop with a model stub, two tools, and safeguards |
| [`ch26_hybrid.swift`](ch26_hybrid.swift) | 26 | — | Memory costs of long contexts in attention and hybrid models |
| [`ch20_bm25.swift`](ch20_bm25.swift) | — | 20 | BM25 search — the core of RAG |
| [`ch22_quantization.swift`](ch22_quantization.swift) | — | 22 | Quantization and the memory cost of weights |

---

## Requirements

Most examples run on macOS, Linux, or Windows with just the **Swift compiler**. The Swift version of `ch18_gpu` uses Accelerate and Metal on macOS. Its GPU benchmarks require a Metal-capable GPU.

**macOS:**

```bash
xcode-select --install      # once: installs the Command Line Tools (incl. swift)
swift --version             # check
```

**Linux / Windows:** install Swift from [swift.org/install](https://www.swift.org/install/).

---

## Running an example

Every file runs in a single line:

```bash
swift ch05_softmax_loss.swift
```

Each file begins with a comment explaining what it does, and most print a short, readable trace of the computation so you can see the idea in action. Several examples use a seeded random generator, so their output is reproducible between runs.

---

## Python versions

The [`python/`](python/) folder has the same examples in plain Python 3. Their output matches the Swift versions character for character, with one exception. In `ch18_gpu`, both versions count the same operations, then benchmark the hardware and libraries available on your machine. The Python version can also use NumPy for the CPU benchmark and MLX for the GPU benchmark.

```bash
python3 python/ch05_softmax_loss.py
```

---

## Going further

- **The full mini-GPT** (Part V of the book) is built on Apple's **MLX** framework and requires a Mac on Apple Silicon. It lives in [swift-language-models](https://github.com/asaptf/swift-language-models) under `mini-gpt/`.
- **The RAG project** (Chapter 23 in the second edition, Chapter 20 in the first) combines the BM25 search in the corresponding BM25 example with a small local model; it's in the same repository under `swift-rag/`.

See **Appendix D** of the book for the full setup guide.

---

## About the book

The book explains how large language models actually work — from "what even is this thing?" all the way to the line of code where your own small model generates its first coherent text. The main text is written in plain language with analogies and pictures; engineering asides go deeper with formulas and code. The source code in this repository is those asides made runnable.

**[Buy on Amazon →](https://www.amazon.com/dp/B0H7BPJLHC)**

*Code examples in **Swift** (pure Swift and MLX). Editions 2.0 and 1.0.*

## License

These code examples are provided for readers of the book to learn from and experiment with.