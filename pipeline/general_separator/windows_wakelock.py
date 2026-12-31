#!/usr/bin/env python3
"""Per-Run Automatic Windows Sleep Prevention (`windows_wakelock.py`).

Uses Win32 `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` so Windows never
puts the PC into idle sleep (`Kernel-Power Event ID 42`) mid-training/bootstrap while keeping
normal 15-minute idle sleep 100% intact the instant the job finishes (and still allowing the
display to turn off normally).

Usage:
  - As a context manager in Python training/pipeline scripts:
      from windows_wakelock import keep_awake
      with keep_awake("Phase-2 Bridge-Flow training"):
          ...
  - As a standalone PID watcher for an already-running process:
      python windows_wakelock.py --watch-pid 30928 --reason "Phase-2 Bridge-Flow"
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import sys
import time
from typing import Iterator

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040


def _set_exec_state(flags: int) -> int:
    if sys.platform != "win32":
        return 1
    try:
        res = ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))
        return int(res)
    except Exception:
        return 0


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok and code.value == STILL_ACTIVE)
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@contextlib.contextmanager
def keep_awake(reason: str = "GPU workload") -> Iterator[bool]:
    """Prevent Windows idle system sleep for the duration of the block, then restore normal sleep."""
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    prev = _set_exec_state(flags)
    acquired = bool(prev != 0)
    if sys.platform == "win32":
        print(
            f"[WakeLock] {'ACTIVE' if acquired else 'FAILED'} (ES_CONTINUOUS|ES_SYSTEM_REQUIRED, "
            f"prev=0x{prev:08x}) — preventing Windows idle sleep during: {reason}",
            flush=True,
        )
    try:
        yield acquired
    finally:
        _set_exec_state(ES_CONTINUOUS)
        if sys.platform == "win32":
            print(f"[WakeLock] RELEASED — normal Windows idle sleep restored ({reason}).", flush=True)


def watch_pid(pid: int, reason: str = "GPU training", poll_s: float = 15.0) -> int:
    """Hold Windows system wake-lock until target `pid` exits, refreshing every `poll_s` seconds."""
    if not _pid_alive(pid):
        print(f"[WakeLock] Target PID {pid} is not running — exiting immediately.", flush=True)
        return 1
    with keep_awake(f"{reason} (PID {pid})") as ok:
        if not ok and sys.platform == "win32":
            return 2
        while _pid_alive(pid):
            # Re-assert periodically so OS idle timer stays continuously pinned
            _set_exec_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            time.sleep(poll_s)
    print(f"[WakeLock] Target PID {pid} exited cleanly — wake-lock released.", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Per-run Windows system wake-lock watcher")
    ap.add_argument("--watch-pid", type=int, required=True, help="PID to watch until exit")
    ap.add_argument("--reason", type=str, default="Phase-2 Bridge-Flow GPU training")
    ap.add_argument("--poll-s", type=float, default=15.0)
    args = ap.parse_args()
    raise SystemExit(watch_pid(args.watch_pid, reason=args.reason, poll_s=args.poll_s))
