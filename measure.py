"""
measure.py
Skrip utama untuk menjalankan seluruh rangkaian benchmark (Concurrent FP32,
Concurrent FP16 Mixed Precision, dan Parallel CPU Multiprocessing) serta
menyimpan laporan metrik performa ke folder results/.
"""

import json
import os
import torch
from common import get_device
from concurrent import run_concurrent_benchmark
from parallel import run_parallel_benchmark

def main():
    device = get_device()
    print(f"[INFO] Menggunakan perangkat utama: {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU Terdeteksi: {torch.cuda.get_device_name(0)}")

    print("\n--- 1. BENCHMARK CONCURRENT (FP32 - TANPA OPTIMASI VRAM) ---")
    res_fp32 = run_concurrent_benchmark(num_batches=12, batch_size=32, use_fp16=False)
    print(f"Waktu Eksekusi Concurrent (FP32): {res_fp32['elapsed_sec']:.4f} detik")
    print(f"Peak VRAM Terpakai (FP32)       : {res_fp32['peak_vram_mb']:.2f} MB")
    print(f"Error Flag Status               : {res_fp32['error_flag']}")
    for log in res_fp32["error_logs"]:
        print("  ->", log)

    print("\n--- 2. BENCHMARK CONCURRENT + OPTIMASI MEMORY (FP16 MIXED PRECISION) ---")
    res_fp16 = run_concurrent_benchmark(num_batches=12, batch_size=32, use_fp16=True)
    print(f"Waktu Eksekusi Concurrent (FP16): {res_fp16['elapsed_sec']:.4f} detik")
    print(f"Peak VRAM Terpakai (FP16)       : {res_fp16['peak_vram_mb']:.2f} MB")

    print("\n--- 3. BENCHMARK PARALLEL (CPU MULTIPROCESSING) ---")
    res_parallel = run_parallel_benchmark(num_batches=4, batch_size=8, num_processes=2)
    print(f"Waktu Eksekusi Parallel (CPU 2-Core): {res_parallel['elapsed_sec']:.4f} detik")

    os.makedirs("results", exist_ok=True)
    summary = {
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "benchmarks": [res_fp32, res_fp16, res_parallel],
    }
    output_path = os.path.join("results", "benchmark_summary.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[INFO] Ringkasan metrik disimpan ke {output_path}")

if __name__ == "__main__":
    main()
