"""Resource guard for running on the shared machine.

The local box is shared with other projects (other GPU jobs, other agents'
builds, WSL). Training/eval tools call this to (a) size themselves to what is
free *right now*, (b) run at below-normal priority, and (c) pause instead of
pushing the machine into swap when someone else needs the memory.

    from resguard import Guard, lower_priority, suggest_threads
    lower_priority()
    guard = Guard(min_ram_gb=2.0)
    ...
    guard.block_until_ok(log=print)     # call between updates; cheap

`torch.cuda.mem_get_info()` is per-process on Windows/WDDM and does not see
other processes' VRAM, so GPU numbers come from `nvidia-smi`.

COMMIT, not RAM, is what kills processes on this box. Windows backs every CUDA
process with committed virtual memory: ~2.3 GB for torch+CUDA itself plus roughly
1 GB of commit per GB of VRAM the process allocates (measured 2026-11-20: a d256
trainer at N=512, micro-batch 2048 commits ~8.8 GB while its working set is only
~2 GB). When the system commit limit (RAM + pagefile) runs out, allocations fail
in whichever process asks next. `Guard` therefore watches free commit as well.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time

try:
    import psutil
except ImportError:          # a bare Linux image: fall back to /proc (Windows needs psutil)
    psutil = None


def _meminfo_gb(key: str) -> float:
    """One /proc/meminfo field in GiB (Linux only; 1e9 = 'plenty' if it cannot be read, so a
    missing file never makes the trainer pause or refuse to start)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 2**20          # kB -> GiB
    except (OSError, ValueError, IndexError):
        pass
    return 1e9


def ram_free_gb() -> float:
    if psutil is None:
        return _meminfo_gb("MemAvailable")
    return psutil.virtual_memory().available / 2**30


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_free_gb() -> float:
    """System-wide commit headroom (commit limit - commit charge). On non-Windows
    systems falls back to available RAM + free swap."""
    if sys.platform == "win32":
        m = _MemStatus()
        m.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPageFile / 2**30
    if psutil is None:
        m = _meminfo_gb("MemAvailable")
        return m if m >= 1e8 else m + _meminfo_gb("SwapFree")
    return (psutil.virtual_memory().available + psutil.swap_memory().free) / 2**30


def process_commit_gb() -> float:
    """This process's committed (private) bytes."""
    if psutil is None:
        try:
            with open("/proc/self/statm", encoding="ascii") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30   # resident pages
        except (OSError, ValueError, IndexError, AttributeError):
            return 0.0
    mi = psutil.Process(os.getpid()).memory_info()
    return getattr(mi, "private", mi.rss) / 2**30


def gpu_stats() -> dict | None:
    """Device-level VRAM (MiB) and utilization (%), all processes. None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        used, total, util = (float(x) for x in out.split(","))
        return {"used_mb": used, "total_mb": total, "free_mb": total - used, "util": util}
    except Exception:
        return None


def cpu_busy_cores(interval: float = 0.5) -> float:
    """Logical cores currently busy (all processes)."""
    if psutil is None:
        try:
            return max(0.0, os.getloadavg()[0])          # 1-minute load average (Linux)
        except (OSError, AttributeError):
            return 0.0
    return psutil.cpu_percent(interval) / 100.0 * psutil.cpu_count()


def suggest_threads(max_threads: int = 10, reserve: int = 2, floor: int = 2) -> int:
    """Rayon thread count that leaves `reserve` cores idle given the current load.

    Counts physical cores: SMT siblings add little for this workload and using
    them starves the desktop.
    """
    physical = (psutil.cpu_count(logical=False) if psutil is not None else None)         or max(1, (os.cpu_count() or 8) // 2)
    busy_physical = cpu_busy_cores() / 2.0  # 2 logical per physical
    free = int(physical - busy_physical - reserve)
    return max(floor, min(max_threads, free))


def lower_priority() -> None:
    """Run this process at below-normal priority so the desktop stays responsive."""
    try:
        if sys.platform == "win32":
            psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(max(0, 5 - os.nice(0)))      # to niceness 5 (absolute, like psutil's nice(5))
    except Exception:
        pass


class Guard:
    """Pause (never crash) when the machine runs short of memory.

    min_ram_gb : block while available system RAM is below this.
    min_commit_gb: block while system commit headroom is below this (see module
                 docstring: this, not RAM, is the limit that kills processes).
    min_vram_mb: block while device-level free VRAM is below this (0 = ignore).
                 Checked at most every `gpu_every_s` seconds (nvidia-smi is slow).
    """

    def __init__(self, min_ram_gb: float = 2.0, min_vram_mb: float = 0.0,
                 gpu_every_s: float = 120.0, poll_s: float = 15.0,
                 max_wait_s: float = 6 * 3600.0, min_commit_gb: float = 2.0):
        self.min_ram_gb = min_ram_gb
        self.min_commit_gb = min_commit_gb
        self.min_vram_mb = min_vram_mb
        self.gpu_every_s = gpu_every_s
        self.poll_s = poll_s
        self.max_wait_s = max_wait_s
        self._last_gpu = 0.0
        self._gpu: dict | None = None
        self.total_paused_s = 0.0

    def snapshot(self, force_gpu: bool = False) -> dict:
        now = time.time()
        if force_gpu or now - self._last_gpu > self.gpu_every_s:
            self._gpu = gpu_stats()
            self._last_gpu = now
        g = self._gpu or {}
        return {"ram_free_gb": ram_free_gb(), "commit_free_gb": commit_free_gb(),
                "gpu_free_mb": g.get("free_mb"), "gpu_util": g.get("util")}

    def _short(self, s: dict) -> str | None:
        if s["ram_free_gb"] < self.min_ram_gb:
            return f"RAM free {s['ram_free_gb']:.1f} GB < {self.min_ram_gb:.1f} GB"
        if s["commit_free_gb"] < self.min_commit_gb:
            return f"commit free {s['commit_free_gb']:.1f} GB < {self.min_commit_gb:.1f} GB"
        if self.min_vram_mb and s["gpu_free_mb"] is not None and s["gpu_free_mb"] < self.min_vram_mb:
            return f"VRAM free {s['gpu_free_mb']:.0f} MiB < {self.min_vram_mb:.0f} MiB"
        return None

    def block_until_ok(self, log=print) -> float:
        """Sleep while resources are short. Returns seconds paused (0 if none)."""
        why = self._short(self.snapshot())
        if why is None:
            return 0.0
        t0 = time.time()
        log(f"[resguard] pausing: {why}")
        while True:
            time.sleep(self.poll_s)
            why = self._short(self.snapshot(force_gpu=True))
            waited = time.time() - t0
            if why is None:
                log(f"[resguard] resuming after {waited:.0f}s")
                self.total_paused_s += waited
                return waited
            if waited > self.max_wait_s:
                raise RuntimeError(f"[resguard] still short after {waited:.0f}s: {why}")


if __name__ == "__main__":
    g = Guard()
    print(g.snapshot(force_gpu=True), "busy cores", round(cpu_busy_cores(), 1),
          "suggest_threads", suggest_threads())
