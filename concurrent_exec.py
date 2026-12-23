"""
concurrent_exec.py
Eksekusi konkuren: beberapa thread berbagi satu model dan satu perangkat (GPU/CPU),
masing-masing thread memakai CUDA Stream sendiri.

Nama file ini sengaja bukan concurrent.py, karena nama itu menutupi modul bawaan
Python `concurrent` (concurrent.futures) yang dibutuhkan PyTorch.
"""

import itertools
import queue
import statistics
import threading
import time

import torch

from common import (
    generate_batches,
    get_device,
    get_peak_vram_mb,
    is_valid_tensor,
    load_model,
    reset_vram_stats,
    warm_up,
)


class AIWorkloadManager:
    """Penjadwal tugas AI berbasis PriorityQueue + Semaphore + Lock."""

    def __init__(self, model, device, max_concurrent: int = 2, pretrained: bool = True,
                 simulate_oom_for=()):
        self.model = model
        self.device = device
        self.pretrained = pretrained
        # Angka prioritas lebih kecil dijalankan lebih dulu.
        self.task_queue = queue.PriorityQueue()
        # Nomor urut: tugas berprioritas sama diproses FIFO, dan PriorityQueue
        # tidak pernah sampai membandingkan tensor (yang akan memicu error).
        self._sequence = itertools.count()
        # Admission control: membatasi tugas yang memakai perangkat bersamaan.
        self.device_semaphore = threading.Semaphore(max_concurrent)
        # Mutex: melindungi results, start_order, error_flag, dan error_logs.
        self.result_lock = threading.Lock()
        # Mutex: model cadangan di CPU hanya dimuat sekali.
        self.fallback_lock = threading.Lock()
        self._cpu_model = None
        # ID tugas yang sengaja dibuat OOM, khusus untuk uji fault tolerance.
        self.simulate_oom_for = set(simulate_oom_for)

        self.results = []
        self.start_order = []
        self.error_flag = False
        self.error_logs = []

    def add_task(self, priority: int, task_id: str, tensor: torch.Tensor) -> None:
        self.task_queue.put((priority, next(self._sequence), task_id, tensor))

    def _report_error(self, message: str) -> None:
        with self.result_lock:
            self.error_flag = True
            self.error_logs.append(message)

    def _save_result(self, task_id, priority, shape, executed_on) -> None:
        with self.result_lock:
            self.results.append({
                "task_id": task_id,
                "priority": priority,
                "output_shape": shape,
                "executed_on": executed_on,
            })

    def _infer(self, task_id, data, stream):
        """Inferensi pada perangkat utama. Mengembalikan bentuk output."""
        if task_id in self.simulate_oom_for:
            raise torch.cuda.OutOfMemoryError("OOM simulasi untuk pengujian")
        with torch.no_grad():
            if stream is None:
                output = self.model(data)
                valid = is_valid_tensor(output)
            else:
                with torch.cuda.stream(stream):
                    output = self.model(data.to(self.device, non_blocking=True))
                    valid = is_valid_tensor(output)
                stream.synchronize()
        if not valid:
            raise ValueError("output model mengandung NaN/Inf")
        return tuple(output.shape)

    def _infer_on_cpu(self, data):
        """Jalur cadangan ketika VRAM habis: inferensi FP32 di CPU."""
        with self.fallback_lock:
            if self._cpu_model is None:
                self._cpu_model = load_model(torch.device("cpu"), pretrained=self.pretrained)
        with torch.no_grad():
            output = self._cpu_model(data.float())
        if not is_valid_tensor(output):
            raise ValueError("output model cadangan mengandung NaN/Inf")
        return tuple(output.shape)

    def _process(self, priority, task_id, data, stream) -> None:
        # Validasi dilakukan sebelum mengambil slot, jadi data korup tidak memakai GPU.
        if not is_valid_tensor(data):
            raise ValueError("input korup (NaN/Inf)")

        out_of_memory = False
        shape = None
        with self.device_semaphore:
            with self.result_lock:
                self.start_order.append(task_id)
            try:
                shape = self._infer(task_id, data, stream)
            except torch.cuda.OutOfMemoryError:
                out_of_memory = True

        # Fallback dijalankan di luar blok except dan di luar semaphore: tensor GPU
        # milik tugas yang gagal sudah terlepas, dan slot GPU bisa dipakai tugas lain.
        if out_of_memory:
            self._report_error(f"[OOM] {task_id} dialihkan ke CPU.")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            shape = self._infer_on_cpu(data)
            self._save_result(task_id, priority, shape, "cpu-fallback")
        else:
            self._save_result(task_id, priority, shape, self.device.type)

    def _worker(self) -> None:
        stream = torch.cuda.Stream() if self.device.type == "cuda" else None
        while True:
            try:
                priority, _, task_id, data = self.task_queue.get_nowait()
            except queue.Empty:
                return
            try:
                self._process(priority, task_id, data, stream)
            except Exception as exc:  # satu tugas gagal tidak boleh mematikan worker
                self._report_error(f"[ERROR] {task_id} gagal: {exc}")
            finally:
                self.task_queue.task_done()

    def run(self, num_workers: int) -> float:
        """Menjalankan semua tugas di antrean dan mengembalikan waktu eksekusi (detik)."""
        threads = [threading.Thread(target=self._worker) for _ in range(num_workers)]
        start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return time.perf_counter() - start


def task_priority(index: int) -> int:
    """Tugas berindeks genap berprioritas tinggi (1), ganjil berprioritas rendah (2)."""
    return 1 if index % 2 == 0 else 2


def run_threaded_benchmark(mode: str, device=None, num_batches: int = 12, batch_size: int = 32,
                           num_workers: int = 4, max_concurrent: int = 2, use_fp16: bool = False,
                           repeats: int = 3, pretrained: bool = True) -> dict:
    """
    Benchmark satu strategi. num_workers=1 dan max_concurrent=1 berarti sekuensial.
    Pemuatan model, pembuatan data, dan warm-up tidak ikut diukur.
    """
    device = device or get_device()
    if use_fp16 and device.type != "cuda":
        raise ValueError("Mode FP16 membutuhkan GPU CUDA.")

    reset_vram_stats(device)
    model = load_model(device, use_fp16=use_fp16, pretrained=pretrained)
    batches = generate_batches(num_batches, batch_size, use_fp16, pin_memory=device.type == "cuda")
    warm_up(model, batches[0], device)
    reset_vram_stats(device)

    times, error_logs = [], []
    for _ in range(repeats):
        manager = AIWorkloadManager(model, device, max_concurrent, pretrained)
        for i, batch in enumerate(batches):
            manager.add_task(task_priority(i), f"Task-{i}", batch)
        times.append(manager.run(num_workers))
        error_logs.extend(manager.error_logs)

    elapsed = statistics.median(times)
    return {
        "mode": mode,
        "device": device.type,
        "batches": num_batches,
        "batch_size": batch_size,
        "workers": num_workers,
        "elapsed_sec": round(elapsed, 4),
        "all_runs_sec": [round(t, 4) for t in times],
        "throughput_img_per_sec": round(num_batches * batch_size / elapsed, 1),
        "peak_vram_mb": round(get_peak_vram_mb(device), 2),
        "completed_tasks": len(manager.results),
        "start_order": manager.start_order,
        "error_flag": bool(error_logs),
        "error_logs": error_logs,
    }


def run_fault_tolerance_test(pretrained: bool = True) -> dict:
    """
    Uji kegagalan, terpisah dari benchmark waktu:
    1 tugas korup (NaN), 1 tugas OOM (disimulasikan), dan 4 tugas normal.
    """
    device = get_device()
    model = load_model(device, pretrained=pretrained)
    manager = AIWorkloadManager(model, device, max_concurrent=2, pretrained=pretrained,
                                simulate_oom_for={"Task-OOM"})
    batches = generate_batches(5, 4)
    for i, batch in enumerate(batches[:4]):
        manager.add_task(task_priority(i), f"Task-{i}", batch)
    manager.add_task(1, "Task-OOM", batches[4])
    manager.add_task(1, "Task-Corrupt", torch.full((1, 3, 224, 224), float("nan")))
    manager.run(num_workers=4)

    done = {r["task_id"]: r["executed_on"] for r in manager.results}
    passed = (
        len(done) == 5
        and done.get("Task-OOM") == "cpu-fallback"
        and "Task-Corrupt" not in done
        and len(manager.error_logs) == 2
    )
    return {
        "passed": passed,
        "error_flag": manager.error_flag,
        "error_logs": manager.error_logs,
        "completed": dict(sorted(done.items())),
        "note": "OOM disimulasikan dengan melempar torch.cuda.OutOfMemoryError",
    }


if __name__ == "__main__":
    print(run_threaded_benchmark("Concurrent (FP32)"))
    print(run_fault_tolerance_test())
