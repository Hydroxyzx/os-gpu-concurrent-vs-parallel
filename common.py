"""
common.py
Modul utilitas bersama untuk pemuatan model ResNet-18, generator tensor sintetis,
pengukuran Peak VRAM, dan validasi integritas data (Fault Tolerance).
"""

import torch
from torchvision import models

def get_device() -> torch.device:
    """Mendeteksi dan mengembalikan perangkat komputasi utama (CUDA GPU atau CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(device: torch.device, use_fp16: bool = False) -> torch.nn.Module:
    """Memuat model pretrained ResNet-18 dalam mode evaluasi."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    model.to(device)
    if use_fp16 and device.type == "cuda":
        model.half()
    return model

def generate_batches(num_batches: int = 12, batch_size: int = 32, use_fp16: bool = False):
    """Menghasilkan daftar tensor citra sintetis berdimensi (B, 3, 224, 224)."""
    dtype = torch.float16 if (use_fp16 and torch.cuda.is_available()) else torch.float32
    return [torch.randn(batch_size, 3, 224, 224, dtype=dtype) for _ in range(num_batches)]

def validate_input_tensor(tensor_data: torch.Tensor) -> bool:
    """Memeriksa apakah tensor mengandung nilai korup (NaN atau Inf)."""
    if torch.isnan(tensor_data).any() or torch.isinf(tensor_data).any():
        return False
    return True

def get_vram_mb(device: torch.device) -> float:
    """Mengukur puncak alokasi memori VRAM dalam Megabytes (MB)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0

def reset_vram_stats(device: torch.device) -> None:
    """Membersihkan cache alokator VRAM dan mereset statistik memori puncak."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
