"""Performance mode: give an export priority while other programs step back.

Nothing here changes other programs permanently. Windows only moves the memory that they are not
using right now out of the way and brings it back as soon as they need it again. Our own priority
ends with the export.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from ruby_ai import ffmpeg

_GIB = 1024**3
# An export needs about 3 GB: 1.7 GB for the AI and 1.2 GB for FFmpeg. Twice that is comfortable.
ENOUGH_FREE_BYTES = 6 * _GIB
_RESERVED_BYTES = 3 * _GIB // 2
_MIN_PROGRAM_BYTES = 500 * 1024**2
# The Windows desktop itself, virtual machines, and recordings must keep running smoothly.
_LEAVE_ALONE = {
    "audiodg.exe",
    "csrss.exe",
    "dwm.exe",
    "explorer.exe",
    "lsass.exe",
    "memory compression",
    "obs64.exe",
    "registry",
    "services.exe",
    "svchost.exe",
    "system",
    "vmmem",
    "vmmemwsl",
    "vmware-vmx.exe",
    "winlogon.exe",
}
_OWN_NAMES = {"python.exe", "pythonw.exe", "ruby-ai-desktop.exe", "ruby.ai.exe"}


@dataclass(slots=True)
class Freed:
    """What `free_memory` achieved."""

    gigabytes: float
    programs: list[str]


@dataclass(slots=True)
class Process:
    pid: int
    parent: int
    name: str


def own_processes(processes: list[Process], pid: int) -> set[int]:
    """Return ruby.ai itself with its window, workers, and FFmpeg."""
    by_pid = {process.pid: process for process in processes}
    root, seen = pid, {pid}
    while (current := by_pid.get(root)) is not None:
        parent = by_pid.get(current.parent)
        if parent is None or parent.pid in seen or parent.name.lower() not in _OWN_NAMES:
            break
        root = parent.pid
        seen.add(root)
    children = defaultdict(list)
    for process in processes:
        children[process.parent].append(process.pid)
    found: set[int] = set()
    queue = [root]
    while queue:
        item = queue.pop()
        if item not in found:
            found.add(item)
            queue += children[item]
    return found


def choose_programs(
    processes: list[Process], memory: dict[int, int], own: set[int]
) -> dict[str, list[int]]:
    """Select big programs, biggest first. A browser counts as one program with all its tabs."""
    groups: dict[str, list[int]] = defaultdict(list)
    for process in processes:
        name = process.name.lower()
        if process.pid in memory and process.pid not in own and name not in _LEAVE_ALONE:
            groups[name].append(process.pid)
    sizes = {name: sum(memory[pid] for pid in pids) for name, pids in groups.items()}
    big = sorted((n for n in groups if sizes[n] >= _MIN_PROGRAM_BYTES), key=lambda n: -sizes[n])
    return {name: groups[name] for name in big}


if sys.platform == "win32":
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class _MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class _MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _PowerThrottling(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    _handle = wintypes.HANDLE
    for _name, _result, _arguments in (
        ("CreateToolhelp32Snapshot", _handle, [wintypes.DWORD, wintypes.DWORD]),
        ("Process32FirstW", wintypes.BOOL, [_handle, ctypes.POINTER(_ProcessEntry)]),
        ("Process32NextW", wintypes.BOOL, [_handle, ctypes.POINTER(_ProcessEntry)]),
        ("CloseHandle", wintypes.BOOL, [_handle]),
        ("OpenProcess", _handle, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]),
        (
            "K32GetProcessMemoryInfo",
            wintypes.BOOL,
            [_handle, ctypes.POINTER(_MemoryCounters), wintypes.DWORD],
        ),
        ("K32EmptyWorkingSet", wintypes.BOOL, [_handle]),
        ("GlobalMemoryStatusEx", wintypes.BOOL, [ctypes.POINTER(_MemoryStatus)]),
        (
            "GetProcessWorkingSetSizeEx",
            wintypes.BOOL,
            [
                _handle,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(wintypes.DWORD),
            ],
        ),
        (
            "SetProcessWorkingSetSizeEx",
            wintypes.BOOL,
            [_handle, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD],
        ),
        ("GetCurrentProcess", _handle, []),
        ("GetPriorityClass", wintypes.DWORD, [_handle]),
        ("SetPriorityClass", wintypes.BOOL, [_handle, wintypes.DWORD]),
        (
            "SetProcessInformation",
            wintypes.BOOL,
            [_handle, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD],
        ),
    ):
        _function = getattr(_kernel32, _name)
        _function.restype = _result
        _function.argtypes = _arguments

    _QUERY_AND_SET_QUOTA = 0x1000 | 0x0100
    _ABOVE_NORMAL = 0x8000

    def free_bytes() -> int | None:
        status = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
        if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullAvailPhys)

    def _list_processes() -> list[Process]:
        snapshot = _kernel32.CreateToolhelp32Snapshot(0x2, 0)
        if snapshot in (None, ctypes.c_void_p(-1).value):
            return []
        try:
            entry = _ProcessEntry(dwSize=ctypes.sizeof(_ProcessEntry))
            found = []
            more = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                found.append(
                    Process(entry.th32ProcessID, entry.th32ParentProcessID, entry.szExeFile)
                )
                more = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
            return found
        finally:
            _kernel32.CloseHandle(snapshot)

    @contextlib.contextmanager
    def _opened(pid: int) -> Iterator[int | None]:
        # Programs of Windows or an administrator refuse this and are simply skipped.
        handle = _kernel32.OpenProcess(_QUERY_AND_SET_QUOTA, False, pid) if pid else None
        try:
            yield handle
        finally:
            if handle:
                _kernel32.CloseHandle(handle)

    def _memory_of(pid: int) -> int | None:
        with _opened(pid) as handle:
            counters = _MemoryCounters(cb=ctypes.sizeof(_MemoryCounters))
            if not handle or not _kernel32.K32GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return None
            return int(counters.WorkingSetSize)

    def free_memory(enough: int = ENOUGH_FREE_BYTES) -> Freed | None:
        """Move idle memory of big programs out of the way when little is left for the export."""
        before = free_bytes()
        if before is None or before >= enough:
            return None
        processes = _list_processes()
        memory = {p.pid: size for p in processes if (size := _memory_of(p.pid)) is not None}
        moved = 0
        programs = []
        for name, pids in choose_programs(
            processes, memory, own_processes(processes, os.getpid())
        ).items():
            total = 0
            for pid in pids:
                with _opened(pid) as handle:
                    if handle and _kernel32.K32EmptyWorkingSet(handle):
                        total += max(0, memory[pid] - (_memory_of(pid) or 0))
            if total:
                moved += total
                programs.append(name.removesuffix(".exe"))
        if not moved:
            return None
        # Windows needs a moment to store what it moved away.
        deadline = time.monotonic() + 4
        while (free_bytes() or 0) - before < moved * 0.9 and time.monotonic() < deadline:
            time.sleep(0.2)
        return Freed(round(max(0, (free_bytes() or before) - before) / _GIB, 1), programs)

    def _set_power_saving(allowed: bool) -> None:
        # Execution speed (1) and timer accuracy (4); a set control bit without state means "never".
        state = _PowerThrottling(1, 0 if allowed else 1 | 4, 0)
        _kernel32.SetProcessInformation(
            _kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)
        )

    @contextlib.contextmanager
    def _reserved_memory() -> Iterator[None]:
        """Keep the AI's memory from being moved to the disk while other programs grow."""
        process = _kernel32.GetCurrentProcess()
        low, high, flags = ctypes.c_size_t(), ctypes.c_size_t(), wintypes.DWORD()
        known = _kernel32.GetProcessWorkingSetSizeEx(
            process, ctypes.byref(low), ctypes.byref(high), ctypes.byref(flags)
        )
        # Lower limit fixed (1), no upper limit (8). Without enough memory this simply fails.
        reserved = known and _kernel32.SetProcessWorkingSetSizeEx(
            process, _RESERVED_BYTES, _RESERVED_BYTES * 2, 1 | 8
        )
        try:
            yield
        finally:
            if reserved:
                _kernel32.SetProcessWorkingSetSizeEx(process, low, high, 2 | 8)

    @contextlib.contextmanager
    def priority() -> Iterator[None]:
        """Prefer this process and the FFmpeg processes it starts, without blocking the PC."""
        process = _kernel32.GetCurrentProcess()
        previous = _kernel32.GetPriorityClass(process)
        _kernel32.SetPriorityClass(process, _ABOVE_NORMAL)
        _set_power_saving(False)
        ffmpeg.extra_creation_flags = _ABOVE_NORMAL
        try:
            with _reserved_memory():
                yield
        finally:
            ffmpeg.extra_creation_flags = 0
            _set_power_saving(True)
            if previous:
                _kernel32.SetPriorityClass(process, previous)

else:

    def free_bytes() -> int | None:
        return None

    def free_memory(enough: int = ENOUGH_FREE_BYTES) -> Freed | None:
        del enough
        return None

    @contextlib.contextmanager
    def priority() -> Iterator[None]:
        yield
