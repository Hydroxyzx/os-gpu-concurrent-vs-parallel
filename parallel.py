"""
parallel.py
Implementasi strategi eksekusi paralel murni menggunakan multiprocessing pada multi-core CPU.
Setiap proses anak memiliki ruang alamat memori virtual dan instansi model yang terisolasi.
"""

import time
import multiprocessing as mp
import torch
from torchvision import models

def _cpu_parallel_worker(tensor_chunk: torch.Tensor):
    """Worker proses terisolasi (terbebas dari Python GIL)."""
    local_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    local_model.eval()
    with torch.no_grad():
        out = local_model(tensor_chunk)
    return tuple(out.shape)

def run_parallel_benchmark(num_batches: int = 4, batch_size: int = 8, num_processes: int = 2):
    """Menjalankan inferensi paralel menggunakan multiprocessing Pool pada CPU."""
    cpu_batches = [torch.randn(batch_size, 3, 224, 224) for _ in range(num_batches)]

    start_time = time.perf_counter()
    with mp.Pool(processes=num_processes) as pool:
        results = pool.map(_cpu_parallel_worker, cpu_batches)
    elapsed = time.perf_counter() - start_time

    return {
        "mode": f"Parallel (CPU {num_processes}-Core)",
        "elapsed_sec": round(elapsed, 4),
        "peak_vram_mb": 0.0,
        "completed_tasks": len(results),
    }

if __name__ == "__main__":
    res_parallel = run_parallel_benchmark()
    print("Hasil Parallel CPU:", res_parallel)
