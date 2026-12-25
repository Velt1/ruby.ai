"""Shareable performance report: what the GPU really does while ruby.ai is working.

The report is only ever written to a local file. The user decides whom to send it to, so every
string is stripped of user names, computer names, file names, and paths first.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import platform
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ruby_ai import __version__
from ruby_ai.config import EnhanceConfig

_GIB = 1024**3
_SMI_FIELDS = (
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "clocks.sm",
    "clocks.max.sm",
    "power.draw",
    "power.limit",
    "temperature.gpu",
    "pstate",
    "clocks_throttle_reasons.active",
)
# HW slowdown, SW thermal, HW thermal, HW power brake. The plain power cap (0x4) is normal load.
_THROTTLE_MASK = 0x8 | 0x20 | 0x40 | 0x80
_WINDOWS_PATH = re.compile(r"(?:\\\\|\b[A-Za-z]:[\\/])[^\"'<>|\r\n]*")
_UNIX_HOME = re.compile(r"/(?:home|Users)/[^\"'<>|\r\n]*")

# CIM class names are the same on every Windows language, unlike `Get-Counter` paths.
WINDOWS_FACTS = """
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$bat = Get-CimInstance Win32_Battery | Select-Object -First 1
$apps = Get-Process | Group-Object ProcessName | ForEach-Object {
  $gb = ($_.Group | Measure-Object WorkingSet64 -Sum).Sum / 1GB
  if ($gb -ge 0.5) { @{ process = $_.Name; gb = [math]::Round($gb, 1) } }
} | Sort-Object { -$_.gb } | Select-Object -First 5
@{
  memory_top = @($apps)
  windows = "$($os.Caption) $($os.Version)"
  cpu = $cpu.Name
  cpu_threads = $cpu.NumberOfLogicalProcessors
  ram_total_gb = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
  ram_free_gb = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
  has_battery = [bool]$bat
  on_battery = ($bat -and $bat.BatteryStatus -eq 1)
} | ConvertTo-Json -Compress
"""
_WINDOWS_GPU_LOAD = """
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$counters = 'GPUPerformanceCounters_'
$raw = 'Win32_PerfRawData_' + $counters + 'GPUEngine'
$names = @{}
Get-Process | ForEach-Object { $names["$($_.Id)"] = $_.ProcessName }
$cpu = Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'"
# The ready-made percentages are unreliable for single queries, so measure over one second.
$before = @{}
Get-CimInstance $raw | ForEach-Object { $before[$_.Name] = $_ }
Start-Sleep -Seconds 1
$engines = Get-CimInstance $raw | ForEach-Object {
  $old = $before[$_.Name]
  if ($old) {
    $ticks = [math]::Max(1, $_.Timestamp_Sys100NS - $old.Timestamp_Sys100NS)
    $percent = 100 * ($_.UtilizationPercentage - $old.UtilizationPercentage) / $ticks
    if ($percent -ge 1) { @{ Name = $_.Name; Percent = [int]$percent } }
  }
}
$memory = Get-CimInstance ('Win32_PerfFormattedData_' + $counters + 'GPUProcessMemory') |
  Where-Object { $_.DedicatedUsage + $_.SharedUsage -gt 100MB }
$row = {
  param($item)
  $null = $item.Name -match 'pid_(\\d+)_luid_(\\w+?)_phys'
  @{ pid = [int]$Matches[1]; process = $names[$Matches[1]]; adapter = $Matches[2] }
}
@{
  cpu_percent = $cpu.PercentProcessorTime
  engines = @($engines | ForEach-Object {
    $r = & $row $_
    $r.engine = ($_.Name -split 'engtype_')[-1]
    $r.percent = $_.Percent
    $r
  })
  memory = @($memory | ForEach-Object {
    $r = & $row $_
    $r.dedicated_mb = [int]($_.DedicatedUsage / 1MB)
    $r.shared_mb = [int]($_.SharedUsage / 1MB)
    $r
  })
} | ConvertTo-Json -Compress -Depth 4
"""


def redact(value: Any, private: Iterable[str] = ()) -> Any:
    """Remove personal data from every string inside a JSON-like value."""
    # Longest first, so that a file name inside a full path cannot leave the folder behind.
    needles = sorted({p for p in private if p and len(p) >= 3}, key=len, reverse=True)

    def clean(text: str) -> str:
        # Known full paths go first: unlike the patterns, they may contain quotes.
        for needle in needles:
            if "/" in needle or "\\" in needle:
                text = re.sub(re.escape(needle), "<Pfad>", text, flags=re.I)
        text = _UNIX_HOME.sub("<Pfad>", _WINDOWS_PATH.sub("<Pfad>", text))
        for needle in needles:
            text = re.sub(rf"(?<!\w){re.escape(needle)}(?!\w)", "<privat>", text, flags=re.I)
        return text

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            return clean(node)
        if isinstance(node, dict):
            return {key: walk(item) for key, item in node.items()}
        if isinstance(node, (list, tuple)):
            return [walk(item) for item in node]
        return node

    return walk(value)


def powershell_json(script: str) -> dict[str, Any] | None:
    if platform.system() != "Windows":
        return None
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x0800_0000),
        )
        data = json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return data if isinstance(data, dict) else None


def summarize_smi(raw: str) -> dict[str, Any] | None:
    """Condense repeated nvidia-smi CSV rows into the values that explain slow GPUs."""
    rows = [[cell.strip() for cell in line.split(",")] for line in raw.splitlines()]
    rows = [row for row in rows if len(row) == len(_SMI_FIELDS)]
    if not rows:
        return None
    columns = dict(zip(_SMI_FIELDS, zip(*rows, strict=True), strict=True))

    def numbers(name: str) -> list[float]:
        found = []
        for cell in columns[name]:
            try:
                found.append(float(cell))
            except ValueError:  # "[N/A]" on many laptop GPUs
                continue
        return found

    def peak(name: str) -> float | None:
        return max(numbers(name), default=None)

    throttle = 0
    for cell in columns["clocks_throttle_reasons.active"]:
        try:
            throttle |= int(cell, 16)
        except ValueError:
            continue
    load = numbers("utilization.gpu")
    return {
        "samples": len(rows),
        "gpu_percent_avg": round(sum(load) / len(load), 1) if load else None,
        "gpu_percent_max": peak("utilization.gpu"),
        "vram_used_mb_max": peak("memory.used"),
        "vram_total_mb": peak("memory.total"),
        "clock_mhz_max": peak("clocks.sm"),
        "clock_mhz_limit": peak("clocks.max.sm"),
        "power_w_max": peak("power.draw"),
        "power_w_limit": peak("power.limit"),
        "temperature_c_max": peak("temperature.gpu"),
        "pstates": sorted(set(columns["pstate"])),
        "throttle_mask": hex(throttle),
        "throttled": bool(throttle & _THROTTLE_MASK),
    }


class GpuSampler:
    """Records nvidia-smi values, plus one Windows load snapshot, while a block is running."""

    def __init__(self) -> None:
        self.nvidia: dict[str, Any] | None = None
        self.windows: dict[str, Any] | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._thread = threading.Thread(target=self._snapshot, daemon=True)

    def _snapshot(self) -> None:
        snapshot = powershell_json(_WINDOWS_GPU_LOAD)
        for row in (snapshot or {}).get("memory") or []:
            # The diagnosis itself is a Python process too and must not look like the export.
            row["is_diagnosis"] = row.get("pid") == os.getpid()
        self.windows = snapshot

    @property
    def snapshot_pending(self) -> bool:
        return self._thread.is_alive()

    def __enter__(self) -> GpuSampler:
        try:
            self._proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    f"--query-gpu={','.join(_SMI_FIELDS)}",
                    "--format=csv,noheader,nounits",
                    "--id=0",
                    "--loop-ms=500",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=(
                    getattr(subprocess, "CREATE_NO_WINDOW", 0x0800_0000)
                    if platform.system() == "Windows"
                    else 0
                ),
            )
        except OSError:
            self._proc = None
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._thread.join(timeout=35)
        if self._proc is not None:
            self._proc.terminate()
            try:
                raw, _ = self._proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                raw = ""
            self.nvidia = summarize_smi(raw)

    def payload(self) -> dict[str, Any]:
        return {"nvidia": self.nvidia, "windows": self.windows}


def measure_model(
    config: EnhanceConfig,
    width: int,
    height: int,
    *,
    budget_sec: float = 12.0,
    observe: bool = True,
) -> dict[str, Any]:
    """Time the user's real model and settings on synthetic frames.

    `observe` additionally records what the graphics card does meanwhile.
    """
    import numpy as np
    import torch

    from ruby_ai.device import query_cuda_memory_info, select_device
    from ruby_ai.models import Restorer

    device = select_device(config.device)
    if device.backend == "cuda":
        # Leftovers of a model measured before would make this one switch to slower tiles.
        gc.collect()
        torch.cuda.empty_cache()
    memory = query_cuda_memory_info(device)
    started = time.perf_counter()
    restorer = Restorer(
        config.model, device, fp16=config.fp16, optimize_gpu=config.optimize_gpu
    )
    result: dict[str, Any] = {
        "backend": device.backend,
        "device": device.name,
        "precision": str(restorer.dtype).removeprefix("torch."),
        "vram_free_gb_before": round(memory[0] / _GIB, 2) if memory else None,
        "load_sec": round(time.perf_counter() - started, 2),
    }

    top = 65535 if config.pipe_bit_depth == 16 else 255
    dtype = np.uint16 if config.pipe_bit_depth == 16 else np.uint8
    rng = np.random.default_rng(0)

    def run(width: int, height: int) -> float:
        frame = rng.integers(0, top, (height, width, 3), dtype=dtype)
        begin = time.perf_counter()
        restorer.restore_batch(
            [frame],
            ai_strength=config.ai_strength or 1.0,
            tile_size=config.tile_size,
            tile_overlap=config.tile_overlap,
            tile_batch_size=config.tile_batch_size,
            tile_blending=config.tile_blending,
            keep_color=config.keep_color,
            recover_details=config.recover_details,
            dehalo=config.dehalo,
            temporal_consistency=config.temporal_consistency,
            scene_change_threshold=config.scene_change_threshold,
        )
        return time.perf_counter() - begin

    # A small frame first: on a CPU, one full frame can take minutes.
    small = 256
    run(small, small)
    small_sec = run(small, small)
    estimate = small_sec * width * height / small**2
    result |= {"frame": f"{width}x{height}", "small_frame_sec": round(small_sec, 3)}
    if estimate > budget_sec * 2:
        return result | {"fps": round(1 / estimate, 3), "estimated": True}

    sampler = GpuSampler()
    with sampler if observe else contextlib.nullcontext():
        run(width, height)  # Warm-up, not counted.
        times: list[float] = []
        begin = time.perf_counter()
        # Fast models need a few more frames until the card reaches its full clock speed.
        while (
            len(times) < 3
            or time.perf_counter() - begin < 2.5
            or (observe and sampler.snapshot_pending)
        ):
            times.append(run(width, height))
            if time.perf_counter() - begin > budget_sec:
                break
    times.sort()
    result |= {
        "fps": round(1 / times[len(times) // 2], 3),
        "estimated": False,
        "frames": len(times),
        "tile_size": restorer.last_tile_size,
        "tile_batch_size": restorer.last_tile_batch_size,
    }
    if observe:
        result["load"] = sampler.payload()
    if device.backend == "cuda":
        result["vram_peak_gb"] = round(torch.cuda.max_memory_reserved() / _GIB, 2)
    return result


def _benchmark_model(config: EnhanceConfig) -> dict[str, Any]:
    from ruby_ai.models import get_model_spec_scale

    width = config.max_short_edge // get_model_spec_scale(config.model)
    return measure_model(config, width, width * 16 // 9 // 2 * 2)


def _benchmark_ffmpeg(config: EnhanceConfig) -> dict[str, Any]:
    """Time reading, filtering, and saving a 4K clip without the neural model."""
    from ruby_ai.ffmpeg import require_binary, subprocess_creation_flags
    from ruby_ai.pipeline import enhance_video

    with tempfile.TemporaryDirectory(prefix="ruby-diagnose-") as tmp:
        clip = Path(tmp) / "clip.mp4"
        source = "testsrc2=size=2160x3840:rate=30:duration=2"
        subprocess.run(
            [require_binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", source]
            + ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip)],
            check=True,
            capture_output=True,
            timeout=90,
            creationflags=subprocess_creation_flags(),
        )
        extension = "mov" if config.codec == "prores_ks" else "mp4"
        result = enhance_video(
            clip,
            Path(tmp) / f"out.{extension}",
            replace(config, model="de-h264", ai_strength=0.0),
            show_progress=False,
        )
    return {
        "fps": round(result.fps, 2),
        "codec": result.codec_used,
        "hwaccel": result.hwaccel_used,
    }


def resource_warnings(
    system: dict[str, Any], free_vram_gb: float | None
) -> list[dict[str, str]]:
    """Explain everything the user can fix before exporting."""
    warnings = []
    free_ram = system.get("ram_free_gb")
    if free_ram is not None and free_ram < 3.0:
        top = ", ".join(
            f"{app['process']} ({app['gb']} GB)" for app in (system.get("memory_top") or [])[:3]
        )
        warnings.append(
            (
                "Arbeitsspeicher ist fast voll",
                f"Nur noch {free_ram} von {system.get('ram_total_gb')} GB frei. Der Export kann "
                "dadurch extrem langsam werden. Bitte Browser und andere Programme schließen."
                + (f" Am meisten belegen: {top}." if top else ""),
            )
        )
    if system.get("on_battery"):
        warnings.append(
            (
                "Laptop läuft im Akkubetrieb",
                "Im Akkubetrieb wird die Grafikkarte stark gebremst. Bitte das Netzteil "
                "anschließen.",
            )
        )
    if free_vram_gb is not None and free_vram_gb < 3.0:
        warnings.append(
            (
                "Zu wenig freier Grafikspeicher",
                f"Nur {free_vram_gb} GB sind frei. Bitte Spiele, Browser und OBS schließen.",
            )
        )
    return [{"status": "warning", "title": t, "detail": d} for t, d in warnings]


def derive_findings(report: dict[str, Any]) -> list[dict[str, str]]:
    """Turn measurements into plain-language causes, most important first."""
    findings: list[dict[str, str]] = []

    def add(status: str, title: str, detail: str) -> None:
        findings.append({"status": status, "title": title, "detail": detail})

    model = report.get("model_test") or {}
    ffmpeg = report.get("ffmpeg_test") or {}
    live = report.get("live_load") or {}
    load = (model.get("load") or live).get("nvidia") or {}
    gpu_check = report.get("gpu_check") or {}

    if gpu_check.get("status") in {"error", "warning"}:
        add("error", gpu_check["title"], gpu_check["detail"])
    elif model.get("backend") == "cpu":
        add("error", "Die KI rechnet auf dem Prozessor", "Die Grafikkarte wird nicht benutzt.")
    for key, label in (("model_test", "KI-Test"), ("ffmpeg_test", "Video-Test")):
        if error := (report.get(key) or {}).get("error"):
            add("error", f"{label} fehlgeschlagen", str(error))

    findings += resource_warnings(report.get("system") or {}, model.get("vram_free_gb_before"))
    if load.get("throttled"):
        add(
            "warning",
            "Grafikkarte wird gedrosselt",
            "Sie bremst wegen Hitze oder Stromversorgung "
            f"(bis {load.get('temperature_c_max')} °C).",
        )
    clock, limit = load.get("clock_mhz_max"), load.get("clock_mhz_limit")
    busy = (load.get("gpu_percent_max") or 0) >= 50
    if clock and limit and busy and clock < limit * 0.5:
        add(
            "warning",
            "Grafikkarte taktet zu niedrig",
            f"Unter Last nur {clock:.0f} von {limit:.0f} MHz. Energieeinstellungen, Netzteil und "
            "Hersteller-Software (Leistungsmodus) prüfen.",
        )

    model_fps, ffmpeg_fps = model.get("fps"), ffmpeg.get("fps")
    if model_fps and ffmpeg_fps and ffmpeg_fps < model_fps:
        add(
            "warning",
            "Video lesen und speichern bremst",
            f"FFmpeg schafft {ffmpeg_fps} fps, die KI {model_fps} fps.",
        )
    if model_fps:
        prefix = "geschätzt " if model.get("estimated") else ""
        add("info", "Gemessenes KI-Tempo", f"{prefix}{model_fps} Bilder pro Sekunde.")
        for job in report.get("jobs") or []:
            if job.get("mode") == "transition" or not job.get("fps"):
                continue
            if job["fps"] < model_fps * 0.5:
                early = (job.get("frames_done") or 0) < 20
                add(
                    "info" if early else "warning",
                    "Letzter Export war langsamer als der Test",
                    f"Export: {job['fps']} fps nach {job.get('frames_done')} Bildern. "
                    + (
                        "Nach so wenigen Bildern ist der Wert noch ungenau."
                        if early
                        else "Ein anderes Programm oder das Video selbst bremst vermutlich."
                    ),
                )
            break
    if live and load.get("gpu_percent_avg") is not None:
        average = load["gpu_percent_avg"]
        add(
            "warning" if average < 40 else "info",
            "Auslastung während des Exports",
            f"Die NVIDIA-Karte war im Schnitt zu {average} % ausgelastet.",
        )
    if windows := live.get("windows"):
        used = sum(
            row.get("dedicated_mb") or 0
            for row in windows.get("memory") or []
            if str(row.get("process")).lower().startswith("python")
            and not row.get("is_diagnosis")
        )
        if used < 500:
            add(
                "error",
                "Export nutzt den Grafikspeicher kaum",
                f"Der laufende Export belegt nur {used} MB. Entweder lädt das KI-Modell noch, "
                "oder es rechnet nicht auf der Grafikkarte.",
            )
        else:
            add("info", "Grafikspeicher des Exports", f"Der Export belegt {used} MB.")
    if report.get("deep"):
        from ruby_ai.deep_diagnosis import deep_findings

        findings += deep_findings(report)
    order = {"error": 0, "warning": 1, "info": 2}
    return sorted(findings, key=lambda item: order[item["status"]])


def build_report(
    config: EnhanceConfig,
    *,
    app: dict[str, Any] | None = None,
    jobs: list[dict[str, Any]] | None = None,
    job_running: bool = False,
    private: Iterable[str] = (),
    request: dict[str, Any] | None = None,
    deep: bool = False,
) -> dict[str, Any]:
    """Collect facts and measurements. A running job is only observed, never disturbed."""
    import torch

    from ruby_ai.device import detect_nvidia_gpu_hardware
    from ruby_ai.diagnostics import diagnose_gpu, list_display_adapters

    def guarded(test: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        try:
            return test()
        except Exception as exc:  # A failing test is itself the most useful result.
            return {"error": f"{type(exc).__name__}: {exc}"[:2000]}

    hardware = detect_nvidia_gpu_hardware()
    report: dict[str, Any] = {
        "report_version": 1,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ruby_ai": __version__,
        "app": app or {},
        "system": powershell_json(WINDOWS_FACTS) or {"os": platform.platform()},
        "adapters": [asdict(a) for a in list_display_adapters() or []],
        "nvidia": hardware,
        "gpu_check": diagnose_gpu(hardware).to_payload(),
        "torch": {"version": torch.__version__, "cuda": torch.version.cuda},
        "settings": asdict(config),
        "request": request,
        "jobs": jobs or [],
    }
    if job_running:
        with GpuSampler() as sampler:
            time.sleep(8)
        report["live_load"] = sampler.payload()
    else:
        report["model_test"] = guarded(lambda: _benchmark_model(config))
        report["ffmpeg_test"] = guarded(lambda: _benchmark_ffmpeg(config))
        if deep:
            from ruby_ai.deep_diagnosis import run_deep_tests

            report["deep"] = run_deep_tests(config, guarded)

    names = [Path.home().name, os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME")]
    report["findings"] = derive_findings(report)
    return redact(report, [*private, *(n for n in names if n)])


def save_report(report: dict[str, Any], directory: Path) -> tuple[Path, str]:
    """Write the report as readable JSON and return its path and text."""
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ruby-diagnose-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(text, encoding="utf-8")
    return path, text
