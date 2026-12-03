# Chapter 18. Why neural networks run on GPUs (Python version).
#
# 1) Count the operations for one token and one matrix product.
# 2) Multiply matrices with Python loops, NumPy on the CPU, and MLX
#    on the GPU. The two libraries are optional.
# 3) Measure memory bandwidth and estimate the token generation rate.
#
# With plain Python you can run the loops and measure CPU memory
# bandwidth. Parts 2 and 3 measure your machine, so results vary.
# The Swift version also includes a custom Metal GPU kernel.
#
# Run:
#     python3 ch18_gpu.py
# To install the optional libraries:
#     pip install numpy mlx

import time

params = 7_000_000_000.0  # open model with 7 billion parameters
flops_per_token = 2 * params  # one multiply and one add per weight
print("1) Counting operations")
print("  One token through a 7-billion-parameter model takes"
      f" ≈ {flops_per_token / 1e9:.0f} billion operations.")
n = 1024
print(f"  Multiplying two {n}×{n} matrices gives {n * n} entries.")
print(f"  Each takes {n} multiplies and {n} adds,"
      f" for ≈ {2 * n ** 3 / 1e9:.2f} billion operations in all.")
print("  Independent entries can be computed in parallel.")


def matrix(n, seed):
    # Deterministic values from -0.5 to 0.5. No RNG needed.
    return [((i * seed + 3) % 17) / 16 - 0.5 for i in range(n * n)]


def matmul_loops(a, b, n):
    # Textbook matrix multiplication uses three nested loops.
    c = [0.0] * (n * n)
    for i in range(n):  # output row
        for j in range(n):  # output column
            s = 0.0
            for k in range(n):
                s += a[i * n + k] * b[k * n + j]
            c[i * n + j] = s
    return c


def gflops(n, t):
    return 2 * n ** 3 / t / 1e9


def best_of(times, body):
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        body()
        best = min(best, time.perf_counter() - start)
    return best


print("\n2) Matrix multiplication benchmarks")
small = 128  # Use a smaller matrix for the slow Python loops.
a1, b1 = matrix(small, 5), matrix(small, 11)
t_loops = best_of(1, lambda: matmul_loops(a1, b1, small))
loops = gflops(small, t_loops)
print(f"  Loops, one CPU core ({small}×{small}):"
      f"  {loops:.3f} GFLOP/s")

big = 2048
try:
    import numpy as np
    a2 = np.array(matrix(big, 5), dtype=np.float32).reshape(big, big)
    b2 = np.array(matrix(big, 11), dtype=np.float32).reshape(big, big)
    a2 @ b2  # warm up
    t_np = best_of(3, lambda: a2 @ b2)
    print(f"  NumPy, CPU ({big}×{big}):"
          f"  {gflops(big, t_np):.1f} GFLOP/s"
          f" ({gflops(big, t_np) / loops:.0f}× as fast as loops)")
except ImportError:
    print("  Skipping NumPy (install with pip install numpy).")

mx = None
try:
    import mlx.core as mx
    ga = mx.array(matrix(big, 5)).reshape(big, big)
    gb = mx.array(matrix(big, 11)).reshape(big, big)
    mx.eval(ga @ gb)  # warm up: eval triggers lazy computation
    t_mx = best_of(3, lambda: mx.eval(ga @ gb))
    print(f"  MLX, {mx.default_device()} ({big}×{big}):"
          f"  {gflops(big, t_mx):.1f} GFLOP/s"
          f" ({gflops(big, t_mx) / loops:.0f}× as fast as loops)")
except ImportError:
    print("  Skipping the GPU (install MLX with pip install mlx).")

print("\n3) Memory bandwidth")
if mx is not None:
    data = mx.zeros((256 * 1024 * 1024,), dtype=mx.float32)  # 1 GiB
    mx.eval(data)
    t_read = best_of(5, lambda: mx.eval(mx.sum(data)))
    bandwidth = 1024 ** 3 / t_read / 1e9
    print(f"  {mx.default_device()} reads from memory at"
          f" ≈ {bandwidth:.0f} GB/s")
    # A dense model reads all its weights for each new token. For a
    # single request, bandwidth divided by weight size gives an upper
    # bound on tokens per second.
    for name, bytes_per_param in [("fp16", 2.0), ("int4", 0.5)]:
        model_gb = params * bytes_per_param / 1e9
        print(f"  7 billion parameters in {name}:"
              f" {model_gb:.1f} GB of weights →"
              f" at most {bandwidth / model_gb:.0f} tokens/s")
else:
    # 256 MiB of nonzero bytes
    buf = bytearray(b"\x01") * (256 * 1024 * 1024)
    t_copy = best_of(5, lambda: bytes(buf))
    bandwidth = 2 * len(buf) / t_copy / 1e9  # read plus write
    print(f"  One CPU core copies ≈ {bandwidth:.0f} GB/s"
          " (reads and writes combined).")
    print("  For the GPU bandwidth limit in tokens/s, run"
          " the Swift version or this program with MLX.")
