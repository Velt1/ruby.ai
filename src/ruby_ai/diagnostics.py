"""Automatic system checks explaining why GPU acceleration is or is not active.

Every check carries a plain-language German explanation plus, where possible, the action that
fixes it, so desktop users never have to interpret raw PyTorch or driver errors.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

NVIDIA_DRIVER_URL = "https://www.nvidia.com/de-de/drivers/"
MIN_NVIDIA_DRIVER = 560

_PCI_VENDORS = {"10DE": "nvidia", "1002": "amd", "8086": "intel"}

# Windows device manager problem codes (ConfigManagerErrorCode).
_CODE_NEEDS_RESTART = 14
_CODE_DISABLED = 22
_CODES_DRIVER_MISSING = frozenset({1, 18, 28})


@dataclass(frozen=True, slots=True)
class DisplayAdapter:
    """A physical graphics adapter as reported by Windows, even without a vendor driver."""

    name: str
    vendor: str
    driver_version: str | None
    problem_code: int


@dataclass(frozen=True, slots=True)
class SystemCheck:
    """One user-facing check. `action` is 'open_url', 'repair', or None."""

    id: str
    code: str
    status: str  # ok | info | warning | error
    title: str
    detail: str
    action: str | None = None
    action_label: str | None = None
    action_url: str | None = None

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


def nvidia_version_from_windows(raw: str | None) -> str | None:
    """Convert a Windows driver version ('32.0.16.2140') to NVIDIA's own scheme ('621.40')."""
    digits = re.sub(r"\D", "", "".join((raw or "").split(".")[-2:]))
    if len(digits) < 5:
        return None
    return f"{int(digits[-5:-2])}.{digits[-2:]}"


def parse_display_adapters(raw_json: str) -> list[DisplayAdapter]:
    """Parse Win32_VideoController JSON, dropping virtual adapters without a known GPU vendor."""
    data = json.loads(raw_json) if raw_json.strip() else []
    adapters: list[DisplayAdapter] = []
    for item in data if isinstance(data, list) else [data]:
        match = re.search(r"VEN_([0-9A-F]{4})", str(item.get("PNPDeviceID") or ""), re.IGNORECASE)
        vendor = _PCI_VENDORS.get(match.group(1).upper()) if match else None
        if vendor is None:
            continue
        adapters.append(
            DisplayAdapter(
                name=str(item.get("Name") or "Unbekannte Grafikkarte"),
                vendor=vendor,
                driver_version=item.get("DriverVersion") or None,
                problem_code=int(item.get("ConfigManagerErrorCode") or 0),
            )
        )
    return adapters


def list_display_adapters() -> list[DisplayAdapter] | None:
    """Return the PC's graphics adapters, or None when they cannot be determined."""
    if platform.system() != "Windows":
        return None
    script = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,DriverVersion,PNPDeviceID,ConfigManagerErrorCode | "
        "ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x0800_0000),
        )
        if proc.returncode != 0:
            return None
        return parse_display_adapters(proc.stdout)
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return None


def _driver_major(version: str | None) -> int | None:
    match = re.match(r"\d+", version or "")
    return int(match.group()) if match else None


def check_gpu(
    *,
    adapters: list[DisplayAdapter] | None,
    nvidia_hw: dict[str, Any] | None,
    torch_version: str,
    torch_cuda_build: str | None,
    cuda_available: bool,
    compute_error: str | None = None,
    cuda_init_error: str | None = None,
    mps_available: bool = False,
    visible_devices: str | None = None,
) -> SystemCheck:
    """Determine the single root cause that decides whether the GPU is used."""

    def result(code: str, status: str, title: str, detail: str, **action: str) -> SystemCheck:
        return SystemCheck("gpu", code, status, title, detail, **action)

    driver_action = {
        "action": "open_url",
        "action_label": "NVIDIA-Treiber herunterladen",
        "action_url": NVIDIA_DRIVER_URL,
    }

    if mps_available:
        return result("ok", "ok", "GPU aktiv", "Apple-Grafik (MPS) wird verwendet.")

    nvidia = next((a for a in adapters or [] if a.vendor == "nvidia"), None)
    name = (nvidia_hw or {}).get("name") or (nvidia.name if nvidia else "NVIDIA-Grafikkarte")

    if cuda_available:
        if compute_error is None:
            return result("ok", "ok", "GPU aktiv", f"{name} wurde erfolgreich getestet.")
        if re.search(r"no kernel image|not compatible", compute_error, re.IGNORECASE):
            return result(
                "gpu_unsupported",
                "error",
                "Grafikkarte passt nicht zum installierten GPU-Paket",
                f"{name} wird vom GPU-Paket (PyTorch {torch_version}) nicht unterstützt. "
                "Das betrifft zum Beispiel die RTX-50-Serie. Ein neuer Treiber hilft hier nicht, "
                "dafür ist ein ruby.ai-Update nötig. Bis dahin rechnet der Prozessor (langsamer).",
            )
        return result(
            "gpu_test_failed",
            "error",
            "Grafikkarte erkannt, aber der Funktionstest ist fehlgeschlagen",
            f"{name} meldet: {compute_error} Bitte den PC neu starten. Hilft das nicht, den "
            "NVIDIA-Treiber neu installieren. Bis dahin rechnet der Prozessor (langsamer).",
            **driver_action,
        )

    if nvidia is None and nvidia_hw is None:
        if adapters is None:
            return result(
                "gpu_unknown",
                "warning",
                "Keine NVIDIA-Grafikkarte gefunden",
                "Die Grafikkarte konnte nicht ausgelesen werden. Falls eine NVIDIA-Karte eingebaut "
                "ist, bitte den aktuellen Treiber installieren und den PC neu starten.",
                **driver_action,
            )
        if adapters:
            names = ", ".join(a.name for a in adapters)
            return result(
                "gpu_vendor_unsupported",
                "warning",
                "Grafikkarte wird nicht unterstützt",
                f"Gefunden: {names}. ruby.ai kann nur NVIDIA-Karten zum Rechnen nutzen. "
                "Es läuft trotzdem, aber langsamer über den Prozessor.",
            )
        return result(
            "gpu_none",
            "warning",
            "Keine Grafikkarte gefunden",
            "Windows meldet keine Grafikkarte. Falls eine NVIDIA-Karte eingebaut ist, bitte "
            "Sitz und Stromanschluss der Karte prüfen. Bis dahin rechnet der Prozessor.",
        )

    problem = nvidia.problem_code if nvidia else 0
    if problem == _CODE_DISABLED:
        return result(
            "gpu_disabled",
            "error",
            "Grafikkarte ist in Windows deaktiviert",
            f"{name} ist ausgeschaltet. Rechtsklick auf Start → Geräte-Manager → Grafikkarten → "
            "Rechtsklick auf die Karte → „Gerät aktivieren“.",
        )
    if problem == _CODE_NEEDS_RESTART:
        return result(
            "restart_required",
            "error",
            "PC-Neustart nötig",
            f"Der Treiber für {name} wird erst nach einem Neustart aktiv.",
        )
    if nvidia_hw is None and (
        problem in _CODES_DRIVER_MISSING
        or (nvidia is not None and "nvidia" not in nvidia.name.lower())
    ):
        return result(
            "driver_missing",
            "error",
            "NVIDIA-Treiber fehlt",
            "Eine NVIDIA-Grafikkarte ist eingebaut, aber ihr Treiber ist nicht installiert. "
            "Treiber herunterladen, installieren, PC neu starten und ruby.ai wieder öffnen. "
            "Das passende GPU-Paket lädt ruby.ai danach selbst.",
            **driver_action,
        )
    if problem:
        return result(
            "gpu_device_problem",
            "error",
            "Windows meldet ein Problem mit der Grafikkarte",
            f"{name} wurde von Windows angehalten (Code {problem}). Bitte den PC neu starten und "
            "den NVIDIA-Treiber neu installieren.",
            **driver_action,
        )

    driver = (nvidia_hw or {}).get("driver_version") or nvidia_version_from_windows(
        nvidia.driver_version if nvidia else None
    )
    major = _driver_major(driver)
    if major is not None and major < MIN_NVIDIA_DRIVER:
        return result(
            "driver_outdated",
            "error",
            "NVIDIA-Treiber ist zu alt",
            f"{name}: installiert ist Version {driver}, benötigt wird mindestens "
            f"{MIN_NVIDIA_DRIVER}. Neuen Treiber installieren und den PC neu starten. Gibt es für "
            "die Karte keinen neueren Treiber, ist sie zu alt für die GPU-Beschleunigung.",
            **driver_action,
        )
    if torch_cuda_build is None:
        return result(
            "torch_cpu_build",
            "error",
            "GPU-Paket fehlt",
            f"{name} und der Treiber {driver or ''} sind in Ordnung, aber es ist nur die "
            f"Prozessor-Version von PyTorch ({torch_version}) installiert. Mit „GPU-Paket "
            "installieren“ lädt ruby.ai die richtige Version.",
            action="repair",
            action_label="GPU-Paket installieren",
        )
    if visible_devices is not None and visible_devices.strip() in {"", "-1"}:
        return result(
            "gpu_hidden",
            "error",
            "Grafikkarte ist durch eine Windows-Einstellung ausgeblendet",
            "Die Umgebungsvariable CUDA_VISIBLE_DEVICES blendet die Karte aus. Bitte unter "
            "„Umgebungsvariablen“ entfernen und ruby.ai neu starten.",
        )
    reason = f" Meldung: {cuda_init_error}" if cuda_init_error else ""
    return result(
        "cuda_inactive",
        "error",
        "NVIDIA-Treiber reagiert nicht",
        f"{name} (Treiber {driver or 'unbekannt'}) ist da, lässt sich aber nicht ansprechen. "
        f"Bitte den PC neu starten. Hilft das nicht, den Treiber neu installieren.{reason}",
        **driver_action,
    )


def check_ffmpeg(ffmpeg_path: str | None, ffprobe_path: str | None) -> SystemCheck:
    missing = [n for n, p in (("FFmpeg", ffmpeg_path), ("FFprobe", ffprobe_path)) if not p]
    if missing:
        return SystemCheck(
            "ffmpeg",
            "ffmpeg_missing",
            "error",
            f"{' und '.join(missing)} fehlt",
            "Ohne dieses Programm können keine Videos gelesen oder gespeichert werden. "
            "Mit „Reparieren“ lädt ruby.ai es neu herunter.",
            action="repair",
            action_label="Reparieren",
        )
    return SystemCheck("ffmpeg", "ok", "ok", "FFmpeg bereit", "Videos lesen und speichern geht.")


def check_nvenc(usable: bool | None, error: str | None, gpu: SystemCheck) -> SystemCheck | None:
    """Report hardware encoding; None when no NVIDIA encoder could be tested."""
    if usable is None:
        return None
    if usable:
        return SystemCheck(
            "nvenc", "ok", "ok", "Schneller Video-Export aktiv", "NVENC wurde erfolgreich getestet."
        )
    detail = "Der Export läuft stattdessen über den Prozessor und dauert länger."
    if gpu.status != "ok":
        return SystemCheck(
            "nvenc",
            "nvenc_blocked",
            "warning",
            "Schneller Video-Export nicht verfügbar",
            f"{detail} Bitte zuerst das Problem mit der Grafikkarte beheben.",
        )
    reason = f" Meldung: {error.strip().splitlines()[0]}" if error and error.strip() else ""
    return SystemCheck(
        "nvenc",
        "nvenc_failed",
        "warning",
        "Schneller Video-Export nicht verfügbar",
        f"{detail} Meist hilft ein aktueller NVIDIA-Treiber.{reason}",
        action="open_url",
        action_label="NVIDIA-Treiber herunterladen",
        action_url=NVIDIA_DRIVER_URL,
    )


def diagnose_gpu(nvidia_hw: dict[str, Any] | None) -> SystemCheck:
    """Collect live facts from Windows and PyTorch and explain the GPU state."""
    import torch

    from ruby_ai.device import cuda_compute_error

    available = bool(torch.cuda.is_available())
    init_error: str | None = None
    if not available and torch.version.cuda is not None:
        try:
            torch.cuda.init()
        except Exception as exc:
            init_error = str(exc).strip().splitlines()[0] if str(exc).strip() else None
    mps = getattr(torch.backends, "mps", None)
    return check_gpu(
        adapters=None if available else list_display_adapters(),
        nvidia_hw=nvidia_hw,
        torch_version=torch.__version__,
        torch_cuda_build=torch.version.cuda,
        cuda_available=available,
        compute_error=cuda_compute_error() if available else None,
        cuda_init_error=init_error,
        mps_available=bool(mps and mps.is_available()),
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
