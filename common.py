"""
common.py
Utilitas bersama: pemuatan model ResNet-18, generator batch sintetis,
pengukuran Peak VRAM, warm-up, dan validasi data.
"""

import gc

import torch
from torchvision import models

SEED = 42


def get_device() -> torch.device:
    """Mengembalikan GPU (CUDA) jika tersedia, selain itu CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(device: torch.device, use_fp16: bool = False, pretrained: bool = True) -> torch.nn.Module:
    """Memuat ResNet-18 dalam mode evaluasi. FP16 hanya berlaku di GPU."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights).eval().to(device)
    if use_fp16 and device.type == "cuda":
        model.half()
    return model


def generate_batches(num_batches: int, batch_size: int, use_fp16: bool = False, pin_memory: bool = False):
    """
    Membuat daftar tensor citra sintetis (B, 3, 224, 224) dengan seed tetap,
    supaya semua strategi memproses data yang sama.
    pin_memory=True mengunci halaman RAM (tidak bisa di-swap) sehingga transfer
    DMA ke GPU dengan non_blocking=True benar-benar asinkron.
    """
    generator = torch.Generator().manual_seed(SEED)
    batches = []
    for _ in range(num_batches):
        batch = torch.randn(batch_size, 3, 224, 224, generator=generator)
        if use_fp16:
            batch = batch.half()
        if pin_memory:
            batch = batch.pin_memory()
        batches.append(batch)
    return batches


def is_valid_tensor(tensor: torch.Tensor) -> bool:
    """True jika tensor tidak mengandung NaN maupun Inf."""
    return bool(torch.isfinite(tensor).all())


def warm_up(model: torch.nn.Module, sample: torch.Tensor, device: torch.device, rounds: int = 3) -> None:
    """Menjalankan inferensi pemanasan agar biaya inisialisasi CUDA/cuDNN tidak ikut terukur."""
    with torch.no_grad():
        for _ in range(rounds):
            model(sample.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()


def get_peak_vram_mb(device: torch.device) -> float:
    """Puncak memori GPU yang dialokasikan PyTorch (MB)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def reset_vram_stats(device: torch.device) -> None:
    """Melepas cache allocator dan mereset statistik memori puncak."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
