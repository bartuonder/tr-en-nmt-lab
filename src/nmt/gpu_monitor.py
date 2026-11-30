"""Sample GPU memory, clock and temperature through the NVIDIA management library."""

import statistics
import threading
from typing import Any

import pynvml

GIB = 1024**3


class GpuMonitor:
    """Memory is the whole device's, so the amount in use before loading is subtracted.

    Without an NVIDIA GPU every summary is ``None``. Create it before the process uses the GPU.
    """

    def __init__(self, index: int = 0, interval: float = 0.02, enabled: bool = True) -> None:
        self.interval = interval
        self.baseline: int | None = None
        self._samples: list[tuple[int, int, int]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = None
        if not enabled:
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except pynvml.NVMLError:
            return
        self.baseline = pynvml.nvmlDeviceGetMemoryInfo(self._handle).used
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def device(self) -> dict[str, Any] | None:
        if self._handle is None:
            return None
        return {
            "name": pynvml.nvmlDeviceGetName(self._handle),
            "driver": pynvml.nvmlSystemGetDriverVersion(),
            "memory_total_gib": pynvml.nvmlDeviceGetMemoryInfo(self._handle).total / GIB,
        }

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()

    def summary(self) -> dict[str, Any] | None:
        """Describe the samples since the last reset."""
        if self._handle is None:
            return None
        self._sample()
        with self._lock:
            memory, clocks, temperatures = zip(*self._samples, strict=True)
        return {
            "peak_vram_gib": (max(memory) - self.baseline) / GIB,
            "sm_clock_mhz_median": statistics.median(clocks),
            "sm_clock_mhz_min": min(clocks),
            "temperature_c_max": max(temperatures),
        }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            pynvml.nvmlShutdown()
            self._handle = self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def _sample(self) -> None:
        sample = (
            pynvml.nvmlDeviceGetMemoryInfo(self._handle).used,
            pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_SM),
            pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU),
        )
        with self._lock:
            self._samples.append(sample)
