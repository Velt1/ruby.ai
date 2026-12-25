"""Thorough diagnosis: export a test video, watch the whole PC meanwhile, and compare two PCs.

Every PC gets exactly the same test video and the same settings. Together with small tests of each
component, two reports show whether a PC is slow because of its hardware or because something
holds it back.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import tempfile
import threading
import time
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ruby_ai.config import EnhanceConfig
from ruby_ai.support_report import (
    _SMI_FIELDS,
    _WINDOWS_GPU_LOAD,
    powershell_json,
    summarize_smi,
)

_MIB = 1024**2
TEST_SECONDS = 10
EXPORT_BUDGET_SEC = 45.0
_CREATE_NO_WINDOW = 0x0800_0000 if platform.system() == "Windows" else 0

# Meaning of the bits that nvidia-smi reports as reasons for a lower clock speed.
_LIMITS = {
    "power_cap": 0x4,
    "hw_slowdown": 0x8,
    "sw_thermal": 0x20,
    "hw_thermal": 0x40,
    "hw_power_brake": 0x80,
}
_POWER_SAVER = "a1841308-3541-4fab-bc81-f71556f20b4a"

_HARDWARE_FACTS = """
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$cs = Get-CimInstance Win32_ComputerSystem
$ram = @(Get-CimInstance Win32_PhysicalMemory)
$page = @(Get-CimInstance Win32_PageFileUsage)
$drive = $env:SystemDrive[0]
$number = (Get-Partition -DriveLetter $drive).DiskNumber
$disk = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq "$number" } | Select-Object -First 1
$graphics = 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers'
@{
  laptop = ($cs.PCSystemType -eq 2)
  model = "$($cs.Manufacturer) $($cs.Model)"
  ram_modules_gb = @($ram | ForEach-Object { [int]($_.Capacity / 1GB) })
  ram_mhz = ($ram | Measure-Object ConfiguredClockSpeed -Minimum).Minimum
  pagefile_used_gb = [math]::Round(($page | Measure-Object CurrentUsage -Sum).Sum / 1024, 1)
  pagefile_size_gb = [math]::Round(($page | Measure-Object AllocatedBaseSize -Sum).Sum / 1024, 1)
  power_plan = [regex]::Match((powercfg /getactivescheme), '[0-9a-f-]{36}').Value
  disk = "$($disk.MediaType) $($disk.BusType)".Trim()
  disk_free_gb = [math]::Round((Get-PSDrive $drive).Free / 1GB, 0)
  gpu_scheduling = (Get-ItemProperty $graphics).HwSchMode
} | ConvertTo-Json -Compress
"""

# One line of JSON per sample, until the process is stopped.
_WATCH_WINDOWS = """
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$p = 'Win32_PerfFormattedData_'
$first = @{}
Get-Process | ForEach-Object { $first[$_.Id] = $_.CPU }
$begin = Get-Date
while ($true) {
  Start-Sleep -Milliseconds 1000
  $m = Get-CimInstance ($p + 'PerfOS_Memory')
  $c = Get-CimInstance ($p + 'Counters_ProcessorInformation') -Filter "Name='_Total'"
  $d = Get-CimInstance ($p + 'PerfDisk_PhysicalDisk') -Filter "Name='_Total'"
  $seconds = ((Get-Date) - $begin).TotalSeconds
  $top = Get-Process | Where-Object { $_.CPU -gt 0 } | Group-Object ProcessName | ForEach-Object {
    $used = 0
    $_.Group | ForEach-Object { $used += $_.CPU - [double]$first[$_.Id] }
    @{ process = $_.Name; cores = [math]::Round($used / $seconds, 2) }
  } | Sort-Object { -$_.cores } | Select-Object -First 6
  @{
    ram_free_mb = $m.AvailableMBytes
    commit_percent = $m.PercentCommittedBytesInUse
    pages_in = $m.PagesInputPersec
    pages_out = $m.PagesOutputPersec
    cpu_percent = $c.PercentProcessorTime
    cpu_clock_percent = $c.PercentProcessorPerformance
    disk_percent = 100 - $d.PercentIdleTime
    top = @($top)
  } | ConvertTo-Json -Compress -Depth 3
  [Console]::Out.Flush()
}
"""


class _TimeUp(Exception):
    """The test export ran long enough."""


def _average(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


class _Watcher:
    """Collects the output lines of a program together with their time."""

    def __init__(self, command: list[str], started: float) -> None:
        self.lines: list[tuple[float, str]] = []
        self._proc: subprocess.Popen[str] | None = None
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8",
                errors="replace",
                creationflags=_CREATE_NO_WINDOW,
            )
        except OSError:
            return
        self._thread = threading.Thread(target=self._read, args=(started,), daemon=True)
        self._thread.start()

    def _read(self, started: float) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            self.lines.append((round(time.perf_counter() - started, 1), line.strip()))

    def stop(self) -> None:
        if self._proc is None:
            return
        self._proc.kill()
        self._proc.wait(timeout=10)
        self._thread.join(timeout=5)


def summarize_windows(samples: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Condense the Windows counters of a whole export."""
    if not samples:
        return None

    def numbers(name: str) -> list[float]:
        return [float(s[name]) for s in samples if isinstance(s.get(name), (int, float))]

    return {
        "samples": len(samples),
        "ram_free_mb_min": min(numbers("ram_free_mb"), default=None),
        "commit_percent_max": max(numbers("commit_percent"), default=None),
        # Memory that had to be fetched back from the disk; one page has 4 KB.
        "paging_mb_s_avg": round((_average(numbers("pages_in")) or 0) * 4 / 1024, 1),
        "paging_mb_s_max": round(max(numbers("pages_in"), default=0) * 4 / 1024, 1),
        "cpu_percent_avg": _average(numbers("cpu_percent")),
        "cpu_clock_percent_avg": _average(numbers("cpu_clock_percent")),
        "disk_percent_avg": _average(numbers("disk_percent")),
        "cpu_top": samples[-1].get("top") or [],
    }


def summarize_limits(rows: list[list[str]]) -> dict[str, float]:
    """Return how often (in percent) each reason held the graphics card back."""
    masks = []
    for row in rows:
        try:
            masks.append(int(row[len(_SMI_FIELDS) - 1], 16))
        except (ValueError, IndexError):
            continue
    return {
        name: round(100 * sum(bool(mask & bit) for mask in masks) / len(masks))
        for name, bit in _LIMITS.items()
        if masks
    }


class _Recorder:
    """Watches graphics card and Windows during the test export."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self._programs: dict[str, Any] | None = None
        self._snapshot = threading.Thread(target=self._look_at_programs, daemon=True)

    def _look_at_programs(self) -> None:
        self._programs = powershell_json(_WINDOWS_GPU_LOAD)
        for rows in (self._programs or {}).values():
            for row in rows if isinstance(rows, list) else ():
                row["is_export"] = row.get("pid") == os.getpid()

    def look_at_programs(self) -> None:
        """Note once, during the real work, which program uses which graphics card."""
        self._snapshot.start()

    def __enter__(self) -> _Recorder:
        fields = [*_SMI_FIELDS, "pcie.link.gen.current", "pcie.link.width.current"]
        self._gpu = _Watcher(
            [
                "nvidia-smi",
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
                "--id=0",
                "--loop-ms=500",
            ],
            self.started,
        )
        self._windows = _Watcher(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WATCH_WINDOWS]
            if platform.system() == "Windows"
            else ["false"],
            self.started,
        )
        return self

    def __exit__(self, *_exc: object) -> None:
        self._gpu.stop()
        self._windows.stop()
        if self._snapshot.is_alive():
            self._snapshot.join(timeout=35)

    def payload(self, begin: float, end: float) -> dict[str, Any]:
        """Summarize what happened between two moments, given in seconds since the start."""
        size = len(_SMI_FIELDS)
        gpu = [(at, [cell.strip() for cell in line.split(",")]) for at, line in self._gpu.lines]
        gpu = [(at, row) for at, row in gpu if len(row) == size + 2]
        # A very short export may end before the first sample; anything is better than nothing.
        rows = [row for at, row in gpu if begin <= at <= end] or [row for _, row in gpu]
        windows: list[tuple[float, dict[str, Any]]] = []
        for at, line in self._windows.lines:
            try:
                windows.append((at, json.loads(line)))
            except ValueError:
                continue
        samples = [s for at, s in windows if begin <= at <= end] or [s for _, s in windows]
        step = max(1, len(gpu) // 40)
        columns = dict(zip(_SMI_FIELDS, range(size), strict=True))
        return {
            "nvidia": summarize_smi("\n".join(",".join(row[:size]) for row in rows)),
            "limited_percent": summarize_limits(rows),
            "pcie": {"gen": rows[-1][size], "width": rows[-1][size + 1]} if rows else None,
            "windows": summarize_windows(samples),
            "programs": self._programs,
            "gpu_timeline": {
                "columns": ["sec", "load_percent", "clock_mhz", "power_w", "temperature_c"],
                "rows": [
                    [
                        at,
                        *(
                            row[columns[name]]
                            for name in (
                                "utilization.gpu",
                                "clocks.sm",
                                "power.draw",
                                "temperature.gpu",
                            )
                        ),
                    ]
                    for at, row in gpu[::step]
                ],
            },
        }


def _gpu_limits() -> dict[str, str]:
    fields = [
        "pcie.link.gen.max",
        "pcie.link.width.max",
        "power.default_limit",
        "power.max_limit",
        "enforced.power.limit",
    ]
    try:
        answer = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader", "--id=0"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
            creationflags=_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(zip(fields, (cell.strip() for cell in answer.stdout.split(",")), strict=False))


def _rate(action: Callable[[], object], amount: float, seconds: float = 1.0) -> float:
    """Return how much an action achieves per second."""
    action()  # Warm-up, not counted.
    count, begin = 0, time.perf_counter()
    while (passed := time.perf_counter() - begin) < seconds or count < 2:
        action()
        count += 1
        if passed > 15:
            break
    return round(count * amount / (time.perf_counter() - begin), 1)


def _measure_computer(folder: Path) -> dict[str, Any]:
    import numpy as np

    def count_up() -> None:
        value = 0
        for number in range(200_000):
            value ^= number

    block = np.random.default_rng(0).integers(0, 64, 2 * _MIB, dtype=np.uint8).tobytes()
    threads = os.cpu_count() or 1
    result: dict[str, Any] = {"cpu_one_core": _rate(count_up, 0.2)}
    with ThreadPoolExecutor(threads) as pool:
        result["cpu_all_cores"] = _rate(
            lambda: list(pool.map(lambda _: zlib.compress(block, 6), range(threads))), threads * 2
        )
    source = np.ones(256 * _MIB, dtype=np.uint8)
    target = np.empty_like(source)
    result["ram_gb_s"] = _rate(lambda: np.copyto(target, source), 0.25)
    path = folder / "disk.bin"
    begin = time.perf_counter()
    with path.open("wb") as handle:
        handle.write(source)
        handle.flush()
        os.fsync(handle.fileno())
    result["disk_write_mb_s"] = round(256 / (time.perf_counter() - begin))
    path.unlink()
    return result


def _measure_graphics_card() -> dict[str, Any]:
    import torch

    size = 4096
    matrix = torch.rand(size, size, device="cuda", dtype=torch.float16)
    large = torch.zeros(256 * _MIB, dtype=torch.uint8, device="cuda")
    part = large[: 128 * _MIB]
    pinned = torch.zeros(128 * _MIB, dtype=torch.uint8).pin_memory()

    def on_gpu(action: Callable[[], object]) -> Callable[[], None]:
        def run() -> None:
            action()
            torch.cuda.synchronize()

        return run

    with torch.inference_mode():
        # The card needs a moment to reach its full clock speed.
        _rate(on_gpu(lambda: matrix @ matrix), 1)
        return {
            "gpu_tflops": _rate(on_gpu(lambda: matrix @ matrix), 2 * size**3 / 1e12, 3.0),
            "vram_gb_s": _rate(on_gpu(large.clone), 0.5),
            "to_gpu_gb_s": _rate(on_gpu(lambda: part.copy_(pinned)), 0.125),
            "from_gpu_gb_s": _rate(on_gpu(lambda: pinned.copy_(part)), 0.125),
        }


def measure_components(folder: Path) -> dict[str, Any]:
    """Test processor, memory, disk, and graphics card one by one, a few seconds each."""
    import torch

    result = _measure_computer(folder)
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        result |= _measure_graphics_card()
        gc.collect()
        torch.cuda.empty_cache()
    return result


def make_test_video(path: Path) -> None:
    """Create the same phone-like clip on every PC."""
    from ruby_ai.ffmpeg import require_binary

    source = f"testsrc2=size=1080x1920:rate=30:duration={TEST_SECONDS}"
    subprocess.run(
        [require_binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", source]
        + ["-vf", "noise=alls=12:allf=t:all_seed=1", "-c:v", "libx264", "-preset", "ultrafast"]
        + ["-crf", "26", "-pix_fmt", "yuv420p", "-threads", "4", str(path)],
        check=True,
        capture_output=True,
        timeout=180,
        creationflags=_CREATE_NO_WINDOW,
    )


def measure_export(
    config: EnhanceConfig, folder: Path, *, budget_sec: float = EXPORT_BUDGET_SEC
) -> dict[str, Any]:
    """Export the test video like a real one, but stop after a while."""
    from ruby_ai.pipeline import enhance_video

    clip = folder / "test.mp4"
    begin = time.perf_counter()
    make_test_video(clip)
    result: dict[str, Any] = {"create_video_sec": round(time.perf_counter() - begin, 1)}
    extension = "mov" if config.codec == "prores_ks" else "mp4"
    stages: dict[str, float] = {}
    at_first: dict[str, float] = {}
    times: list[float] = []

    with _Recorder() as recorder:

        def on_progress(done: int, _total: int | None) -> None:
            times.append(time.perf_counter() - recorder.started)
            if done == 1:
                at_first.update(stages)
                recorder.look_at_programs()
            if times[-1] > budget_sec:
                raise _TimeUp

        try:
            enhance_video(
                clip,
                folder / f"test-export.{extension}",
                config,
                show_progress=False,
                on_progress=on_progress,
                stages=stages,
            )
        except _TimeUp:
            result["stopped_early"] = True
    first = times[0]
    # The first picture includes loading the model, so it says nothing about the speed.
    measured = len(times) > 2
    span = max(1e-6, times[-1] - first) if measured else first
    result |= {
        "frames": len(times),
        "first_frame_sec": round(first, 1),
        "fps": round((len(times) - 1 if measured else 1) / span, 3),
        "load": recorder.payload(first if measured else 0.0, times[-1]),
    }
    if measured and stages:
        used = {name: stages[name] - at_first.get(name, 0.0) for name in stages}
        result["time_percent"] = {
            name: round(100 * seconds / span) for name, seconds in used.items()
        }
    return result


def run_deep_tests(
    config: EnhanceConfig, guarded: Callable[[Callable[[], dict[str, Any]]], dict[str, Any]]
) -> dict[str, Any]:
    """Measure everything that the short diagnosis leaves out."""
    with tempfile.TemporaryDirectory(prefix="ruby-diagnose-", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        return {
            "hardware": powershell_json(_HARDWARE_FACTS) or {},
            "gpu_limits": _gpu_limits(),
            "components": guarded(lambda: measure_components(folder)),
            "export": guarded(lambda: measure_export(config, folder)),
        }


def deep_findings(report: dict[str, Any]) -> list[dict[str, str]]:
    """Explain the thorough measurements in plain language."""
    deep = report.get("deep") or {}
    hardware = deep.get("hardware") or {}
    components = deep.get("components") or {}
    export = deep.get("export") or {}
    load = export.get("load") or {}
    windows = load.get("windows") or {}
    limited = load.get("limited_percent") or {}
    nvidia = load.get("nvidia") or {}
    found: list[dict[str, str]] = []

    def add(status: str, title: str, detail: str) -> None:
        found.append({"status": status, "title": title, "detail": detail})

    for part, label in ((components, "Einzeltest"), (export, "Test-Export")):
        if part.get("error"):
            add("error", f"{label} fehlgeschlagen", str(part["error"]))
    if fps := export.get("fps"):
        add(
            "info",
            "Tempo beim Test-Export",
            f"{fps} Bilder pro Sekunde ({export.get('frames')} Bilder gemessen).",
        )
    if (windows.get("paging_mb_s_avg") or 0) >= 5:
        add(
            "error",
            "Windows lagert Arbeitsspeicher auf die Festplatte aus",
            f"Während des Exports wurden im Schnitt {windows['paging_mb_s_avg']} MB pro Sekunde "
            "zurückgeholt. Das bremst alles stark. Browser und andere große Programme schließen.",
        )
    heat = max(limited.get("sw_thermal", 0), limited.get("hw_thermal", 0))
    if heat >= 10:
        add(
            "error",
            "Grafikkarte wird zu heiß",
            f"In {heat} % der Zeit hat sie wegen Hitze gebremst "
            f"(bis {nvidia.get('temperature_c_max')} °C). Lüfter und Staub prüfen, Laptop erhöht "
            "hinstellen.",
        )
    if limited.get("hw_power_brake", 0) >= 10:
        add(
            "error",
            "Grafikkarte bekommt zu wenig Strom",
            f"In {limited['hw_power_brake']} % der Zeit wurde sie von außen gebremst. Netzteil "
            "und Stromkabel prüfen, beim Laptop das Original-Netzteil benutzen.",
        )
    programs = load.get("programs") or {}
    own_memory = [row for row in programs.get("memory") or [] if row.get("is_export")]
    if own_memory and (moved := sum(row.get("shared_mb") or 0 for row in own_memory)) >= 1500:
        add(
            "error",
            "Der Grafikspeicher läuft über",
            f"{moved} MB des Exports liegen im viel langsameren Arbeitsspeicher. Andere Programme, "
            "die die Grafikkarte nutzen, schließen.",
        )
    if own_memory and sum(row.get("dedicated_mb") or 0 for row in own_memory) < 500:
        add(
            "error",
            "Der Export nutzt den Grafikspeicher kaum",
            "Die KI rechnet wahrscheinlich nicht auf der NVIDIA-Karte.",
        )
    clock, top_clock = nvidia.get("clock_mhz_max"), nvidia.get("clock_mhz_limit")
    if clock and top_clock and clock < top_clock * 0.6 and not heat:
        add(
            "warning",
            "Grafikkarte läuft nicht mit vollem Takt",
            f"Höchstens {clock:.0f} von {top_clock:.0f} MHz bei {nvidia.get('power_w_max')} Watt.",
        )
    if hardware.get("power_plan") == _POWER_SAVER:
        add("warning", "Windows ist im Energiesparmodus", "Bitte auf „Ausbalanciert“ stellen.")
    clock_percent = windows.get("cpu_clock_percent_avg")
    if clock_percent and clock_percent < 70:
        add(
            "warning",
            "Prozessor wird gebremst",
            f"Er läuft nur mit {clock_percent} % seines normalen Takts. Meist liegt das an Hitze "
            "oder am Energiemodus.",
        )
    speed = components.get("to_gpu_gb_s")
    if speed and speed < 5:
        add(
            "warning",
            "Langsame Verbindung zur Grafikkarte",
            f"Nur {speed} GB pro Sekunde. Steckt die Karte im obersten, langen Steckplatz?",
        )
    if len(hardware.get("ram_modules_gb") or []) == 1:
        add(
            "warning",
            "Nur ein Speicherriegel eingebaut",
            "Mit zwei gleichen Riegeln wäre der Arbeitsspeicher etwa doppelt so schnell.",
        )
    if str(hardware.get("disk", "")).upper().startswith("HDD"):
        add("warning", "Windows liegt auf einer langsamen Festplatte", "Eine SSD hilft deutlich.")
    own = {"python", "ffmpeg", "nvidia-smi", "powershell", "idle"}
    others = [
        app
        for app in windows.get("cpu_top") or []
        if str(app.get("process")).lower() not in own and (app.get("cores") or 0) >= 1
    ]
    if others:
        names = ", ".join(f"{a['process']} ({a['cores']} Kerne)" for a in others[:3])
        add(
            "warning", "Andere Programme beschäftigen den Prozessor", f"Während des Tests: {names}."
        )
    if share := export.get("time_percent"):
        read, ai, save = (share.get(name, 0) for name in ("read", "ai", "save"))
        cause = (
            "Das Lesen des Videos bremst (Prozessor)."
            if read > max(ai, save)
            else "Das Speichern des Videos bremst (Prozessor oder Video-Encoder)."
            if save > ai
            else "Die KI-Berechnung bestimmt das Tempo, so soll es sein."
        )
        add(
            "warning" if max(read, save) > ai else "info",
            "Wo die Zeit bleibt",
            f"KI {ai} %, Warten auf das Lesen {read} %, Warten auf das Speichern {save} %. {cause}",
        )
        used = nvidia.get("gpu_percent_avg")
        if used is not None and used < 60 and ai > 60:
            add(
                "warning",
                "Die Grafikkarte wartet oft",
                f"Sie war nur zu {used} % beschäftigt, obwohl die KI dran war.",
            )
    return found


_ROWS = (
    ("Export (Bilder/s)", ("deep", "export", "fps")),
    ("Nur KI (Bilder/s)", ("model_test", "fps")),
    ("Nur Video lesen/speichern (Bilder/s)", ("ffmpeg_test", "fps")),
    ("Grafikkarte: Rechenleistung", ("deep", "components", "gpu_tflops")),
    ("Grafikkarte: Speichertempo", ("deep", "components", "vram_gb_s")),
    ("Verbindung zur Grafikkarte", ("deep", "components", "to_gpu_gb_s")),
    ("Prozessor: ein Kern", ("deep", "components", "cpu_one_core")),
    ("Prozessor: alle Kerne", ("deep", "components", "cpu_all_cores")),
    ("Arbeitsspeicher", ("deep", "components", "ram_gb_s")),
    ("Festplatte", ("deep", "components", "disk_write_mb_s")),
)


def compare_reports(theirs: dict[str, Any], own: dict[str, Any]) -> dict[str, Any]:
    """Put both PCs side by side and tell expected slowness from everything else."""

    def value(report: dict[str, Any], path: tuple[str, ...]) -> float | None:
        node: Any = report
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        return float(node) if isinstance(node, (int, float)) and node > 0 else None

    rows = []
    factors: dict[str, float] = {}
    for label, path in _ROWS:
        a, b = value(theirs, path), value(own, path)
        if a and b:
            factors[path[-1] if path[0] == "deep" else path[0]] = b / a
            rows.append({"label": label, "theirs": a, "own": b, "factor": round(b / a, 1)})

    def times(factor: float) -> str:
        return f"{factor:.1f}".replace(".", ",") + "-mal"

    summary = ""
    total, card = factors.get("fps"), factors.get("gpu_tflops")
    if total and card:
        summary = f"Dieser PC exportiert {times(total)} so schnell. "
        rest = total / card
        if rest < 1.5:
            summary += (
                f"Das passt zu den Grafikkarten: Diese hier rechnet {times(card)} so schnell."
            )
        else:
            summary += (
                f"Die Grafikkarte erklärt davon nur das {times(card).replace('-mal', '-Fache')}. "
                f"Der andere PC ist also etwa {times(rest)} langsamer, als er sein müsste."
            )
            alone = factors.get("model_test")
            if alone and alone / card < 1.5:
                summary += " Die KI allein läuft dort normal, erst der ganze Export bremst."
    return {"rows": rows, "summary": summary}
