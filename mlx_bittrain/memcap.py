"""memcap — hold an MLX process to a memory cap, and run any module under that cap.

The cap comes from MLX_BITTRAIN_MEM_GB (the `governed` wrapper sets it to the lease size).
Without the variable nothing changes.

MLX keeps freed GPU buffers in a cache. By default that cache may grow to the memory limit,
which is 1.5x the recommended working set. So a long run can hold far more than it uses.
apply() limits that cache. It also starts a watchdog thread.
When active + cached memory passes the cap, the watchdog prints one JSON line and exits with code 70.

usage: python -m mlx_bittrain.memcap -m MODULE [args...]
       python -m mlx_bittrain.memcap -m mlx_lm dwq --model ...
"""
import json
import os
import runpy
import sys
import threading
import time

import mlx.core as mx

GB = 1 << 30
EXIT_OVER_CAP = 70


def _watch(cap: int, every: float) -> None:
    peak = 0
    while True:
        used = mx.get_active_memory() + mx.get_cache_memory()
        peak = max(peak, used)
        if used > cap:
            print(json.dumps({"memcap": "over", "used_gb": round(used / GB, 2), "cap_gb": round(cap / GB, 2),
                              "peak_gb": round(peak / GB, 2), "pid": os.getpid()}), file=sys.stderr, flush=True)
            os._exit(EXIT_OVER_CAP)
        time.sleep(every)


def apply(every: float = 2.0) -> float | None:
    """Apply the cap from MLX_BITTRAIN_MEM_GB; return the cap in GB, or None when unset."""
    raw = os.environ.get("MLX_BITTRAIN_MEM_GB")
    if not raw:
        return None
    cap_gb = float(raw)
    cap = int(cap_gb * GB)
    mx.set_memory_limit(cap)
    mx.set_cache_limit(min(cap // 8, 2 * GB))
    threading.Thread(target=_watch, args=(cap, every), daemon=True, name="memcap").start()
    print(json.dumps({"memcap": "on", "cap_gb": cap_gb, "cache_gb": round(min(cap // 8, 2 * GB) / GB, 2),
                      "pid": os.getpid()}), file=sys.stderr, flush=True)
    return cap_gb


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] != "-m":
        sys.exit("usage: python -m mlx_bittrain.memcap -m MODULE [args...]")
    module = sys.argv[2]
    apply()
    sys.argv = [module] + sys.argv[3:]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
