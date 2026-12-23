"""
parallel.py
Eksekusi paralel di CPU multi-core memakai multiprocessing.Pool.
Setiap proses punya ruang alamat, interpreter (GIL), dan salinan model sendiri.
"""

import multiprocessing as mp
import statistics
import time

import torch

from common import generate_batches, is_valid_tensor, load_model
from concurrent_exec import task_priority

# Diisi satu kali per proses anak oleh _init_worker.
_model = None
_barrier = None


def _init_worker(barrier, pretrained: bool) -> None:
    """Memuat model sekali per proses, bukan sekali per tugas."""
    global _model, _barrier
    torch.set_num_threads(1)  # 1 proses = 1 core, mencegah oversubscription
    _model = load_model(torch.device("cpu"), pretrained=pretrained)
    _barrier = barrier


def _wait_ready(_):
    """Menahan setiap proses sampai semua proses selesai memuat model."""
    _barrier.wait(timeout=300)


def _run_task(task):
    """Menjalankan satu tugas. Kegagalan dikembalikan sebagai data, bukan crash."""
    task_id, tensor = task
    try:
        if not is_valid_tensor(tensor):
            raise ValueError("input korup (NaN/Inf)")
        with torch.no_grad():
            output = _model(tensor)
        if not is_valid_tensor(output):
            raise ValueError("output model mengandung NaN/Inf")
        return {"task_id": task_id, "output_shape": tuple(output.shape), "error": None}
    except Exception as exc:
        return {"task_id": task_id, "output_shape": None, "error": f"[ERROR] {task_id} gagal: {exc}"}


def _create_pool(num_processes: int, pretrained: bool):
    # spawn: aman dipakai setelah CUDA/thread aktif di proses induk (fork bisa deadlock).
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(num_processes, initializer=_init_worker,
                    initargs=(ctx.Barrier(num_processes), pretrained))
    pool.map(_wait_ready, range(num_processes), chunksize=1)
    return pool


def run_parallel_benchmark(mode: str = "CPU Parallel", num_batches: int = 4, batch_size: int = 8,
                           num_processes: int = 2, repeats: int = 3, pretrained: bool = True) -> dict:
    """Waktu startup proses dan waktu inferensi diukur terpisah."""
    batches = generate_batches(num_batches, batch_size)
    tasks = [(f"Task-{i}", b) for i, b in enumerate(batches)]
    # sorted() stabil: prioritas 1 dikirim ke pool lebih dulu, urutan lainnya tetap.
    tasks = [t for _, t in sorted(enumerate(tasks), key=lambda x: task_priority(x[0]))]

    start = time.perf_counter()
    with _create_pool(num_processes, pretrained) as pool:
        startup = time.perf_counter() - start
        pool.map(_run_task, tasks, chunksize=1)  # warm-up, tidak diukur

        times, error_logs = [], []
        for _ in range(repeats):
            start = time.perf_counter()
            results = list(pool.imap_unordered(_run_task, tasks, chunksize=1))
            times.append(time.perf_counter() - start)
            error_logs.extend(r["error"] for r in results if r["error"])

    elapsed = statistics.median(times)
    return {
        "mode": mode,
        "device": "cpu",
        "batches": num_batches,
        "batch_size": batch_size,
        "workers": num_processes,
        "elapsed_sec": round(elapsed, 4),
        "all_runs_sec": [round(t, 4) for t in times],
        "process_startup_sec": round(startup, 4),
        "throughput_img_per_sec": round(num_batches * batch_size / elapsed, 1),
        "peak_vram_mb": 0.0,
        "completed_tasks": sum(r["error"] is None for r in results),
        "start_order": [task_id for task_id, _ in tasks],
        "error_flag": bool(error_logs),
        "error_logs": error_logs,
    }


def run_parallel_fault_test(pretrained: bool = True) -> dict:
    """Satu tugas korup di antara dua tugas normal; proses lain harus tetap selesai."""
    batches = generate_batches(2, 2)
    tasks = [("Task-0", batches[0]),
             ("Task-Corrupt", torch.full((1, 3, 224, 224), float("nan"))),
             ("Task-1", batches[1])]
    with _create_pool(2, pretrained) as pool:
        results = pool.map(_run_task, tasks, chunksize=1)
    errors = [r["error"] for r in results if r["error"]]
    completed = [r["task_id"] for r in results if r["error"] is None]
    return {
        "passed": completed == ["Task-0", "Task-1"] and len(errors) == 1,
        "error_flag": bool(errors),
        "error_logs": errors,
        "completed": completed,
    }


if __name__ == "__main__":
    print(run_parallel_benchmark())
