// Chapter 18. Why neural networks run on GPUs.
//
// 1) Count the operations for one token and one matrix product.
// 2) Multiply matrices four ways: loops on one CPU core, Apple's
//    Accelerate CPU library, a GPU kernel with one thread per output
//    entry, and Apple's GPU library (Metal Performance Shaders).
// 3) Measure GPU memory bandwidth and estimate the generation rate.
//
// Accelerate and Metal come with macOS. Parts 2 and 3 measure your
// machine, so results vary.
//
// Run:
//     swift ch18_gpu.swift
// For a fair timing comparison, compile the loops with optimizations:
//     swiftc -O ch18_gpu.swift -o ch18_gpu && ./ch18_gpu

import Foundation
import Accelerate
import Metal
import MetalPerformanceShaders

func fmt(_ x: Double, _ digits: Int = 1) -> String {
    String(format: "%.\(digits)f", x)
}

// --------------------------------------------------------------
// 1) Count operations without timing anything.
// --------------------------------------------------------------
let params = 7_000_000_000.0  // open model with 7 billion parameters
let flopsPerToken = 2 * params  // one multiply and one add per weight
print("1) Counting operations")
print("  One token through a 7-billion-parameter model takes",
      "≈ \(fmt(flopsPerToken / 1e9, 0)) billion operations.")
let n = 1024
print("  Multiplying two \(n)×\(n) matrices gives \(n * n) entries.")
print("  Each takes \(n) multiplies and \(n) adds,",
      "for ≈ \(fmt(2 * pow(Double(n), 3) / 1e9, 2)) billion",
      "operations in all.")
print("  Independent entries can be computed in parallel.")

// --------------------------------------------------------------
// 2) Multiply the same matrices four ways.
// --------------------------------------------------------------
// Deterministic values from -0.5 to 0.5. No RNG needed.
func matrix(_ n: Int, _ seed: Int) -> [Float] {
    (0 ..< n * n).map { Float(($0 * seed + 3) % 17) / 16 - 0.5 }
}

// (a) Textbook matrix multiplication uses three nested loops.
func matmulLoops(_ a: [Float], _ b: [Float], _ n: Int) -> [Float] {
    var c = [Float](repeating: 0, count: n * n)
    for i in 0 ..< n {  // output row
        for j in 0 ..< n {  // output column
            var sum: Float = 0
            for k in 0 ..< n { sum += a[i * n + k] * b[k * n + j] }
            c[i * n + j] = sum
        }
    }
    return c
}

// (b) Accelerate distributes the work across CPU cores and uses
//     vector instructions and the processor's matrix units.
func matmulAccelerate(_ a: [Float], _ b: [Float], _ n: Int)
    -> [Float] {
    var c = [Float](repeating: 0, count: n * n)
    vDSP_mmul(a, 1, b, 1, &c, 1,
              vDSP_Length(n), vDSP_Length(n), vDSP_Length(n))
    return c
}

// (c) A GPU kernel runs on many threads at once. A grid of threads
//     replaces the two outer loops, with one thread per output entry.
let shaderSource = """
#include <metal_stdlib>
using namespace metal;

kernel void matmul(device const float* A [[buffer(0)]],
                   device const float* B [[buffer(1)]],
                   device float*       C [[buffer(2)]],
                   constant uint&      n [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= n || gid.y >= n) return;
    float sum = 0;
    for (uint k = 0; k < n; k++) {
        sum += A[gid.y * n + k] * B[k * n + gid.x];
    }
    C[gid.y * n + gid.x] = sum;
}

// Read a large buffer. Each thread sums its share of the values.
kernel void readAll(device const float4* data [[buffer(0)]],
                    device float*        out  [[buffer(1)]],
                    constant uint&       count [[buffer(2)]],
                    uint id [[thread_position_in_grid]],
                    uint threads [[threads_per_grid]]) {
    float4 sum = 0;
    for (uint i = id; i < count; i += threads) sum += data[i];
    out[id] = sum.x + sum.y + sum.z + sum.w;
}
"""

guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
    print("\nNo Metal GPU found. Skipping parts 2 and 3.")
    exit(0)
}
let library = try! device.makeLibrary(source: shaderSource,
                                      options: nil)
let matmulPipeline = try! device.makeComputePipelineState(
    function: library.makeFunction(name: "matmul")!)
let readPipeline = try! device.makeComputePipelineState(
    function: library.makeFunction(name: "readAll")!)

// Run the kernel and return its GPU time in seconds.
func runOnGPU(_ pipeline: MTLComputePipelineState,
              grid: MTLSize, group: MTLSize,
              _ setup: (MTLComputeCommandEncoder) -> Void) -> Double {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    setup(enc)
    enc.dispatchThreads(grid, threadsPerThreadgroup: group)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return cb.gpuEndTime - cb.gpuStartTime
}

func matmulGPU(_ a: [Float], _ b: [Float], _ n: Int)
    -> (result: [Float], seconds: Double) {
    let bytes = n * n * MemoryLayout<Float>.size
    let bufA = device.makeBuffer(bytes: a, length: bytes)!
    let bufB = device.makeBuffer(bytes: b, length: bytes)!
    let bufC = device.makeBuffer(length: bytes)!
    var size = UInt32(n)
    var best = Double.infinity
    for _ in 0 ..< 3 {  // best of three runs
        let t = runOnGPU(
            matmulPipeline,
            grid: MTLSize(width: n, height: n, depth: 1),
            group: MTLSize(width: 16, height: 16, depth: 1)
        ) { enc in
            enc.setBuffer(bufA, offset: 0, index: 0)
            enc.setBuffer(bufB, offset: 0, index: 1)
            enc.setBuffer(bufC, offset: 0, index: 2)
            enc.setBytes(&size, length: 4, index: 3)
        }
        best = min(best, t)
    }
    let out = bufC.contents()
        .bindMemory(to: Float.self, capacity: n * n)
    return (Array(UnsafeBufferPointer(start: out, count: n * n)),
            best)
}

// (d) Metal Performance Shaders uses the same formula but splits the
//     matrices into tiles that fit in fast memory close to the GPU
//     cores. This reduces repeated reads from slower memory.
func matmulMPS(_ a: [Float], _ b: [Float], _ n: Int)
    -> (result: [Float], seconds: Double) {
    let rowBytes = n * MemoryLayout<Float>.size
    let desc = MPSMatrixDescriptor(rows: n, columns: n,
                                   rowBytes: rowBytes,
                                   dataType: .float32)
    let mA = MPSMatrix(
        buffer: device.makeBuffer(bytes: a, length: n * rowBytes)!,
        descriptor: desc)
    let mB = MPSMatrix(
        buffer: device.makeBuffer(bytes: b, length: n * rowBytes)!,
        descriptor: desc)
    let bufC = device.makeBuffer(length: n * rowBytes)!
    let mC = MPSMatrix(buffer: bufC, descriptor: desc)
    let mul = MPSMatrixMultiplication(device: device, resultRows: n,
                                      resultColumns: n,
                                      interiorColumns: n)
    var best = Double.infinity
    for _ in 0 ..< 3 {
        let cb = queue.makeCommandBuffer()!
        mul.encode(commandBuffer: cb, leftMatrix: mA,
                   rightMatrix: mB, resultMatrix: mC)
        cb.commit()
        cb.waitUntilCompleted()
        best = min(best, cb.gpuEndTime - cb.gpuStartTime)
    }
    let out = bufC.contents()
        .bindMemory(to: Float.self, capacity: n * n)
    return (Array(UnsafeBufferPointer(start: out, count: n * n)),
            best)
}

func seconds(_ body: () -> Void) -> Double {
    let start = DispatchTime.now().uptimeNanoseconds
    body()
    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
}

func gflops(_ n: Int, _ t: Double) -> Double {
    2 * pow(Double(n), 3) / t / 1e9
}

// First check that all four methods agree.
let small = 256
let a1 = matrix(small, 5), b1 = matrix(small, 11)
let ref = matmulLoops(a1, b1, small)
let diffAcc = zip(ref, matmulAccelerate(a1, b1, small))
    .map { abs($0 - $1) }.max()!
let diffGPU = zip(ref, matmulGPU(a1, b1, small).result)
    .map { abs($0 - $1) }.max()!
let diffMPS = zip(ref, matmulMPS(a1, b1, small).result)
    .map { abs($0 - $1) }.max()!
print("\n2) Matrix multiplication benchmarks")
print("  \(small)×\(small) check, largest difference from loops:",
      "Accelerate \(String(format: "%.1e", diffAcc)),",
      "our kernel \(String(format: "%.1e", diffGPU)),",
      "MPS \(String(format: "%.1e", diffMPS))")

// Use smaller matrices for the slow loops. Compare speeds in GFLOP/s
// (billions of operations per second) to account for matrix size.
let tLoops = seconds { _ = matmulLoops(a1, b1, small) }
let big = 2048
let a2 = matrix(big, 5), b2 = matrix(big, 11)
_ = matmulAccelerate(a2, b2, big)  // warm up
var tAcc = Double.infinity
for _ in 0 ..< 3 {
    tAcc = min(tAcc, seconds { _ = matmulAccelerate(a2, b2, big) })
}
let tGPU = matmulGPU(a2, b2, big).seconds
let tMPS = matmulMPS(a2, b2, big).seconds

let loops = gflops(small, tLoops)
print("  Loops, one CPU core (\(small)×\(small)): ",
      "\(fmt(loops, 2)) GFLOP/s")
func ms(_ t: Double) -> String { "\(fmt(t * 1000)) ms" }
print("  Accelerate, CPU (\(big)×\(big)):",
      "\(fmt(gflops(big, tAcc))) GFLOP/s, \(ms(tAcc))",
      "(\(fmt(gflops(big, tAcc) / loops, 0))× as fast as loops)")
print("  Our GPU kernel (\(big)×\(big)):",
      "\(fmt(gflops(big, tGPU))) GFLOP/s, \(ms(tGPU))",
      "(\(fmt(gflops(big, tGPU) / loops, 0))× as fast as loops)")
print("  Apple GPU library (\(big)×\(big)):",
      "\(fmt(gflops(big, tMPS))) GFLOP/s, \(ms(tMPS))",
      "(\(fmt(gflops(big, tMPS) / loops, 0))× as fast as loops)")

// --------------------------------------------------------------
// 3) Memory bandwidth.
// --------------------------------------------------------------
let floatCount = 256 * 1024 * 1024  // 1 GiB of floats
let data = device.makeBuffer(length: floatCount * 4,
                             options: .storageModePrivate)!
let threads = 64 * 1024
let partial = device.makeBuffer(length: threads * 4)!
var count4 = UInt32(floatCount / 4)
var tRead = Double.infinity
for _ in 0 ..< 5 {
    tRead = min(tRead, runOnGPU(
        readPipeline,
        grid: MTLSize(width: threads, height: 1, depth: 1),
        group: MTLSize(width: 256, height: 1, depth: 1)
    ) { enc in
        enc.setBuffer(data, offset: 0, index: 0)
        enc.setBuffer(partial, offset: 0, index: 1)
        enc.setBytes(&count4, length: 4, index: 2)
    })
}
let bandwidth = Double(floatCount * 4) / tRead / 1e9  // GB/s
print("\n3) Memory bandwidth")
print("  The GPU reads from memory at ≈ \(fmt(bandwidth, 0)) GB/s")

// A dense model reads all its weights for each new token. For a
// single request, bandwidth divided by weight size gives an upper
// bound on tokens per second. The KV cache and other memory traffic
// can only lower that bound.
for (name, bytesPerParam) in [("fp16", 2.0), ("int4", 0.5)] {
    let modelGB = params * bytesPerParam / 1e9
    let tokens = bandwidth / modelGB
    print("  7 billion parameters in \(name):",
          "\(fmt(modelGB)) GB of weights →",
          "at most \(fmt(tokens, 0)) tokens/s")
}
let fp16Tokens = bandwidth / (params * 2 / 1e9)
let need = fp16Tokens * flopsPerToken / (gflops(big, tMPS) * 1e9)
print("  That rate takes only ≈ \(fmt(need * 100, 0))% of the",
      "GPU's measured matrix multiplication throughput.")
