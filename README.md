# Konkuren vs Paralel pada Satu GPU

Tugas **Assessment of Learning (AoL) Operating Systems (`COMP6716031`) — Kelas LA75 (BINUS University)**: membandingkan dua strategi eksekusi beban kerja AI (*ResNet-18 Inference*) pada perangkat keras GPU NVIDIA dan CPU multi-core, serta mengukur konsumsi memori GPU (**Peak VRAM**) dan **waktu eksekusi**.

## Anggota Kelompok
- **Muhammad Athar Pasha** (`2802539141`)
- **Fadhli Whilwatikta Kibiandhika** (`2802555965`)
- **Muhammad Nizham Irfan** (`2802525230`)

## Struktur Repositori
- `common.py` — Utilitas pemuatan model ResNet-18, generator batch tensor sintetis, pelacakan `Peak VRAM`, dan validasi input korup (`NaN`/`Inf`).
- `concurrent.py` — Implementasi `AIWorkloadManager` menggunakan *multi-threading*, *CUDA Streams*, `PriorityQueue`, `Semaphore` (*admission control*), `Mutex Lock`, optimasi *Mixed Precision (FP16)*, dan *CPU fallback* saat terjadi *CUDA Out-of-Memory*.
- `parallel.py` — Implementasi eksekusi paralel terisolasi menggunakan `multiprocessing.Pool` pada multi-core CPU.
- `measure.py` — Skrip orkestrasi utama untuk menjalankan seluruh skenario *benchmark* dan menyimpan ringkasan metrik ke `results/`.
- `results/benchmark_summary.json` — Hasil pengukuran kuantitatif aktual pada **NVIDIA Tesla T4 GPU (Google Colab)**.
- `requirements.txt` — Daftar dependensi Python (`torch`, `torchvision`).

## Cara Menjalankan
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan skrip pengukuran utama:
   ```bash
   python measure.py
   ```

## Ringkasan Hasil Eksperimen (NVIDIA Tesla T4 GPU)

| Strategi Eksekusi | Beban Kerja | Waktu Eksekusi | Peak VRAM | Catatan Sistem Operasi & Performa |
| :--- | :---: | :---: | :---: | :--- |
| **Concurrent (FP32 Baseline)** | 12 batch × 32 | `2.2581 s` | `473.44 MB` | Mencakup unduh checkpoint awal; `Error Flag: True` mencegat `Task-Corrupt` tanpa crash. |
| **Concurrent + Optimasi (FP16)** | 12 batch × 32 | `0.6145 s` | `297.71 MB` | **Hemat VRAM 37.1%** (`175.73 MB`) dan **3.67x lebih cepat** lewat *working set reduction*. |
| **Parallel (CPU 2-Core)** | 4 batch × 8 | `2.1332 s` | `0.00 MB` | Ruang alamat terisolasi di RAM host; terikat throughput ALU CPU & overhead `spawn`. |
