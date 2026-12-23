Hardware: Tesla T4 | CPU core: 2 | PyTorch 2.14.1+cu130 | median dari 3 run

### Eksperimen A

| Strategi | Beban | Waktu (s) | Speedup | Throughput (img/s) | Peak VRAM (MB) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Sequential (FP32) | 12 x 32 | 0.5974 | 1.00x | 642.8 | 304.38 |
| Concurrent (FP32) | 12 x 32 | 0.4411 | 1.35x | 870.6 | 604.57 |
| Concurrent (FP16) | 12 x 32 | 0.3615 | 1.65x | 1062.2 | 479.21 |

### Eksperimen B (CPU)

| Strategi | Beban | Waktu (s) | Speedup | Throughput (img/s) | Peak VRAM (MB) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| CPU Sequential | 4 x 8 | 1.8458 | 1.00x | 17.3 | 0.00 |
| CPU Concurrent (2 thread) | 4 x 8 | 1.3236 | 1.39x | 24.2 | 0.00 |
| CPU Parallel (2 proses) | 4 x 8 | 1.4379 | 1.28x | 22.3 | 0.00 |

FP16 vs FP32 (konkuren): VRAM 20.7% lebih hemat, kecepatan 1.22x.

Startup proses paralel (spawn + muat model): 6.4486 s, tidak termasuk kolom Waktu.
