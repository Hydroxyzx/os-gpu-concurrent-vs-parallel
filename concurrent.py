"""
concurrent.py
Implementasi AIWorkloadManager untuk eksekusi konkuren (Multi-Threading + CUDA Streams)
dengan penjadwalan PriorityQueue, Admission Control (Semaphore), Mutex Lock,
optimasi Mixed Precision (FP16), dan mekanisme Fault Tolerance (CPU Fallback).
"""

import time
import queue
import threading
import torch
from torchvision import models
from common import (
    get_device,
    load_model,
    generate_batches,
    validate_input_tensor,
    get_vram_mb,
    reset_vram_stats,
)

class AIWorkloadManager:
    def __init__(self, model: torch.nn.Module, device: torch.device, max_concurrent_gpu: int = 2):
        self.model = model
        self.device = device
        # PriorityQueue: Tugas dengan angka prioritas lebih kecil diproses terlebih dahulu
        self.task_queue = queue.PriorityQueue()
        # Counting Semaphore: Membatasi akses GPU serentak agar mencegah CUDA Out-of-Memory
        self.gpu_semaphore = threading.Semaphore(max_concurrent_gpu)
        # Mutex Lock: Melindungi penulisan hasil & log metrik bersama dari Race Condition
        self.result_lock = threading.Lock()
        self.results = []
        self.error_flag = False
        self.error_logs = []

    def add_task(self, priority: int, task_id: str, input_tensor: torch.Tensor) -> None:
        self.task_queue.put((priority, task_id, input_tensor))

    def _worker(self, worker_id: int) -> None:
        stream = torch.cuda.Stream() if self.device.type == "cuda" else None

        while True:
            try:
                priority, task_id, data = self.task_queue.get_nowait()
            except queue.Empty:
                break

            with self.gpu_semaphore:
                try:
                    # Deteksi dini data korup (NaN / Inf)
                    if not validate_input_tensor(data):
                        raise ValueError(f"Corrupt Input terdeteksi pada Task {task_id}")

                    if self.device.type == "cuda":
                        with torch.cuda.stream(stream):
                            data_gpu = data.to(self.device, non_blocking=True)
                            with torch.no_grad():
                                output = self.model(data_gpu)
                        stream.synchronize()
                    else:
                        with torch.no_grad():
                            output = self.model(data)

                    with self.result_lock:
                        self.results.append((task_id, priority, tuple(output.shape)))

                except torch.cuda.OutOfMemoryError:
                    # Graceful Degradation: Bersihkan cache VRAM dan alihkan ke Host CPU
                    with self.result_lock:
                        self.error_flag = True
                        self.error_logs.append(f"[OOM WARNING] Task {task_id} dialihkan ke CPU.")
                    torch.cuda.empty_cache()
                    cpu_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).eval()
                    with torch.no_grad():
                        output = cpu_model(data.float().cpu())
                    with self.result_lock:
                        self.results.append((task_id, priority, tuple(output.shape)))

                except Exception as exc:
                    with self.result_lock:
                        self.error_flag = True
                        self.error_logs.append(f"[ERROR] Task {task_id} gagal: {str(exc)}")
                finally:
                    self.task_queue.task_done()

    def run_concurrent(self, num_workers: int = 4) -> float:
        start_time = time.perf_counter()
        threads = []
        for i in range(num_workers):
            t = threading.Thread(target=self._worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        return time.perf_counter() - start_time

def run_concurrent_benchmark(num_batches: int = 12, batch_size: int = 32, use_fp16: bool = False):
    device = get_device()
    reset_vram_stats(device)

    model = load_model(device, use_fp16=use_fp16)
    batches = generate_batches(num_batches=num_batches, batch_size=batch_size, use_fp16=use_fp16)

    manager = AIWorkloadManager(model, device, max_concurrent_gpu=2)
    for idx, batch in enumerate(batches):
        priority = 1 if idx % 2 == 0 else 2
        manager.add_task(priority, f"Task-{idx}", batch)

    # Uji Fault Tolerance pada baseline FP32 dengan menyisipkan data korup (NaN)
    if not use_fp16:
        corrupt_tensor = torch.full((1, 3, 224, 224), float("nan"))
        manager.add_task(1, "Task-Corrupt", corrupt_tensor)

    elapsed = manager.run_concurrent(num_workers=4)
    peak_vram = get_vram_mb(device)

    return {
        "mode": "Concurrent (FP16)" if use_fp16 else "Concurrent (FP32)",
        "elapsed_sec": round(elapsed, 4),
        "peak_vram_mb": round(peak_vram, 2),
        "error_flag": manager.error_flag,
        "error_logs": manager.error_logs,
        "completed_tasks": len(manager.results),
    }

if __name__ == "__main__":
    res_fp32 = run_concurrent_benchmark(use_fp16=False)
    print("Hasil Concurrent FP32:", res_fp32)
    res_fp16 = run_concurrent_benchmark(use_fp16=True)
    print("Hasil Concurrent FP16:", res_fp16)
