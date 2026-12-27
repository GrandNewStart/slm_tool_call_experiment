"""VRAM telemetry with three sources, from most to least backend-specific.

1. llama.cpp's own allocation log (model / KV / compute buffer sizes per device). Exact accounting
   of what the server allocated; works under WSL2 where NVML process accounting is unreliable.
2. NVML (pynvml) device memory sampling, for peak device usage during a run window.
3. `nvidia-smi` subprocess sampling as a fallback (WSL2 ships it in /usr/lib/wsl/lib).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

_BUF = re.compile(r"(?P<dev>[A-Za-z0-9_]+?)(?:_Mapped)?\s+(?:(?P<kind>model|KV|compute|output)\s+buffer size)"
                  r"\s*=\s*(?P<mb>[\d.]+)\s*MiB", re.IGNORECASE)
_PROJECTED = re.compile(r"projected to use (?P<mb>\d+) MiB of device memory")
_FIT_DONE = "fitting params to free memory took"


def llama_log_buffers(log_path: Path) -> dict[str, float]:
    """Device (non-CPU) memory allocated by llama-server, in MiB, from its startup log (needs -lv >= 4).

    llama.cpp first runs a memory-fitting dry run (logging placeholder sizes and a projected total),
    then the real allocation; only lines after the dry run are counted. Returns keys among
    model / kv / compute / output, plus `projected_total` from the dry run when present.
    """
    lines = log_path.read_text(errors="replace").splitlines()
    out: dict[str, float] = {}
    start = 0
    for i, line in enumerate(lines):
        m = _PROJECTED.search(line)
        if m:
            out["projected_total"] = float(m.group("mb"))
        if _FIT_DONE in line:
            start = i + 1
    for line in lines[start:]:
        if "llama_server" in line and "listening" in line:
            break
        m = _BUF.search(line)
        if m and not m.group("dev").upper().startswith("CPU"):
            kind = m.group("kind").lower()
            out[kind] = out.get(kind, 0.0) + float(m.group("mb"))
    return out


def _nvidia_smi() -> str | None:
    return shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").exists() else None)


def gpu_name() -> str | None:
    smi = _nvidia_smi()
    if not smi:
        return None
    out = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True)
    return out.stdout.strip() or None


class VramSampler:
    """Background sampler of device memory used (MiB); `peak_mb` after `stop()`."""

    def __init__(self, interval_s: float = 0.05, device: int = 0):
        self.interval, self.device = interval_s, device
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._read = self._init_reader()

    def _init_reader(self):
        try:
            import pynvml  # nvidia-ml-py

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device)
            self.source = "nvml"
            return lambda: pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20
        except Exception:
            smi = _nvidia_smi()
            if smi:
                self.source = "nvidia-smi"

                def read() -> float:
                    out = subprocess.run([smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                          f"--id={self.device}"], capture_output=True, text=True)
                    return float(out.stdout.strip().splitlines()[0])
                return read
        self.source = "none"
        return None

    @property
    def available(self) -> bool:
        return self._read is not None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(self._read())
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self) -> "VramSampler":
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def peak_mb(self) -> float | None:
        return max(self.samples) if self.samples else None
