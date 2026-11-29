"""Report the PyTorch and GPU setup and time a small matrix multiplication.

Exits with status 1 when CUDA is not available.
"""

import platform
import sys
import time

import torch

MATRIX_SIZE = 4096
ITERATIONS = 50
WARMUP_ITERATIONS = 5
GIB = 1024**3


def matmul_tflops(dtype: torch.dtype) -> float:
    a = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device="cuda", dtype=dtype)
    b = torch.randn_like(a)
    for _ in range(WARMUP_ITERATIONS):
        torch.matmul(a, b)
    # CUDA calls are asynchronous: synchronize on both sides of the timed region.
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        torch.matmul(a, b)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return 2 * MATRIX_SIZE**3 * ITERATIONS / elapsed / 1e12


def report(label: str, value: object) -> None:
    print(f"{label:<16}{value}")


def main() -> int:
    report("python", platform.python_version())
    report("torch", torch.__version__)
    report("torch CUDA", torch.version.cuda)
    available = torch.cuda.is_available()
    report("CUDA available", available)
    if not available:
        return 1
    # Read memory before the benchmark allocates anything.
    free, total = torch.cuda.mem_get_info()
    bf16 = torch.cuda.is_bf16_supported()
    report("GPU", torch.cuda.get_device_name())
    report("bf16 supported", bf16)
    report("VRAM free", f"{free / GIB:.2f} GiB of {total / GIB:.2f} GiB")
    dtypes = [torch.float32, torch.bfloat16] if bf16 else [torch.float32]
    for dtype in dtypes:
        name = str(dtype).removeprefix("torch.")
        report(f"matmul {name}", f"{matmul_tflops(dtype):.1f} TFLOP/s (n={MATRIX_SIZE})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
