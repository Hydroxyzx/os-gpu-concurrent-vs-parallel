"""
measure.py
Skrip utama: menjalankan semua benchmark dan uji fault tolerance, lalu menyimpan
hasil ke results/benchmark_summary.json dan results/benchmark_table.md.

Eksperimen A (perangkat utama, beban 12 x 32): sekuensial vs konkuren vs konkuren FP16
Eksperimen B (CPU, beban 4 x 8)              : sekuensial vs konkuren vs paralel
Perbandingan hanya sah di dalam eksperimen yang sama, karena bebannya sama.
"""

import argparse
import json
import os
import platform

import torch

from common import get_device
from concurrent_exec import run_fault_tolerance_test, run_threaded_benchmark
from parallel import run_parallel_benchmark, run_parallel_fault_test


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark konkuren vs paralel (ResNet-18)")
    p.add_argument("--repeats", type=int, default=3, help="jumlah pengulangan; waktu = median")
    p.add_argument("--batches", type=int, default=12, help="jumlah batch eksperimen A")
    p.add_argument("--batch-size", type=int, default=32, help="ukuran batch eksperimen A")
    p.add_argument("--random-weights", action="store_true",
                   help="tanpa mengunduh bobot pretrained (untuk uji offline)")
    return p.parse_args()


def add_speedup(results):
    """Speedup dihitung terhadap baris pertama (sekuensial) di eksperimen yang sama."""
    base = results[0]["elapsed_sec"]
    for r in results:
        r["speedup_vs_sequential"] = round(base / r["elapsed_sec"], 2)


def show(r):
    print(f"  {r['mode']:<32} {r['elapsed_sec']:>9.4f} s | {r['throughput_img_per_sec']:>8.1f} img/s"
          f" | {r['peak_vram_mb']:>8.2f} MB | error: {r['error_flag']}")
    for log in r["error_logs"]:
        print("    ->", log)


def to_markdown(summary) -> str:
    lines = [f"Hardware: {summary['hardware']} | CPU core: {summary['cpu_cores']} | "
             f"PyTorch {summary['torch_version']} | median dari {summary['repeats']} run", ""]
    for title, key in (("Eksperimen A", "experiment_a"), ("Eksperimen B (CPU)", "experiment_b_cpu")):
        lines += [f"### {title}", "",
                  "| Strategi | Beban | Waktu (s) | Speedup | Throughput (img/s) | Peak VRAM (MB) |",
                  "| :--- | :---: | ---: | ---: | ---: | ---: |"]
        for r in summary[key]:
            lines.append(f"| {r['mode']} | {r['batches']} x {r['batch_size']} | {r['elapsed_sec']:.4f} | "
                         f"{r['speedup_vs_sequential']:.2f}x | {r['throughput_img_per_sec']:.1f} | "
                         f"{r['peak_vram_mb']:.2f} |")
        lines.append("")
    if "fp16_vs_fp32" in summary:
        c = summary["fp16_vs_fp32"]
        lines += [f"FP16 vs FP32 (konkuren): VRAM {c['vram_savings_percent']}% lebih hemat, "
                  f"kecepatan {c['speedup']}x.", ""]
    startup = summary["experiment_b_cpu"][-1]["process_startup_sec"]
    lines.append(f"Startup proses paralel (spawn + muat model): {startup} s, tidak termasuk kolom Waktu.")
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    device = get_device()
    pretrained = not args.random_weights
    hardware = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({platform.machine()})"
    print(f"[INFO] Perangkat utama: {device} - {hardware}")

    print("\n--- EKSPERIMEN A: SEKUENSIAL vs KONKUREN ---")
    common = dict(device=device, num_batches=args.batches, batch_size=args.batch_size,
                  repeats=args.repeats, pretrained=pretrained)
    exp_a = [
        run_threaded_benchmark("Sequential (FP32)", num_workers=1, max_concurrent=1, **common),
        run_threaded_benchmark("Concurrent (FP32)", num_workers=4, max_concurrent=2, **common),
    ]
    if device.type == "cuda":
        exp_a.append(run_threaded_benchmark("Concurrent (FP16)", num_workers=4, max_concurrent=2,
                                            use_fp16=True, **common))
    add_speedup(exp_a)
    for r in exp_a:
        show(r)
    if device.type != "cuda":
        print("  [SKIP] Concurrent (FP16) dilewati karena membutuhkan GPU.")
    print("  Urutan mulai (konkuren FP32):", " ".join(exp_a[1]["start_order"]))

    print("\n--- EKSPERIMEN B: SEKUENSIAL vs KONKUREN vs PARALEL (CPU) ---")
    # Tiap worker dibatasi 1 thread intra-op supaya jumlah core per worker sama.
    default_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    common = dict(num_batches=4, batch_size=8, repeats=args.repeats, pretrained=pretrained)
    cpu = torch.device("cpu")
    exp_b = [
        run_threaded_benchmark("CPU Sequential", device=cpu, num_workers=1, max_concurrent=1, **common),
        run_threaded_benchmark("CPU Concurrent (2 thread)", device=cpu, num_workers=2,
                               max_concurrent=2, **common),
        run_parallel_benchmark("CPU Parallel (2 proses)", num_processes=2, **common),
    ]
    torch.set_num_threads(default_threads)
    add_speedup(exp_b)
    for r in exp_b:
        show(r)
    print(f"  Startup proses paralel: {exp_b[-1]['process_startup_sec']:.4f} s (diukur terpisah)")

    print("\n--- UJI FAULT TOLERANCE ---")
    faults = {"concurrent": run_fault_tolerance_test(pretrained),
              "parallel": run_parallel_fault_test(pretrained)}
    for name, r in faults.items():
        print(f"  {name}: {'LULUS' if r['passed'] else 'GAGAL'} (error_flag={r['error_flag']})")
        for log in r["error_logs"]:
            print("    ->", log)

    summary = {
        "hardware": hardware,
        "cpu_cores": os.cpu_count(),
        "torch_version": torch.__version__,
        "model": f"ResNet-18 ({'pretrained' if pretrained else 'bobot acak'})",
        "data": "tensor sintetis (B, 3, 224, 224)",
        "repeats": args.repeats,
        "experiment_a": exp_a,
        "experiment_b_cpu": exp_b,
        "fault_tolerance": faults,
    }
    if device.type == "cuda":
        fp32, fp16 = exp_a[1], exp_a[2]
        summary["fp16_vs_fp32"] = {
            "vram_savings_percent": round(100 * (1 - fp16["peak_vram_mb"] / fp32["peak_vram_mb"]), 1),
            "speedup": round(fp32["elapsed_sec"] / fp16["elapsed_sec"], 2),
        }

    os.makedirs("results", exist_ok=True)
    with open("results/benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open("results/benchmark_table.md", "w", encoding="utf-8") as f:
        f.write(to_markdown(summary))
    print("\n[INFO] Hasil disimpan ke results/benchmark_summary.json dan results/benchmark_table.md")


if __name__ == "__main__":
    main()
