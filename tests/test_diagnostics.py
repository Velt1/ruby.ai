"""Tests for the automatic GPU/system diagnosis."""

import json

import pytest

from ruby_ai import device
from ruby_ai.diagnostics import (
    DisplayAdapter,
    check_ffmpeg,
    check_gpu,
    check_nvenc,
    nvidia_version_from_windows,
    parse_display_adapters,
)

HW = {"name": "NVIDIA GeForce RTX 3080", "driver_version": "566.36", "vram_mb": 10240}


def _nvidia(name="NVIDIA GeForce RTX 3080", driver="32.0.15.6636", code=0) -> DisplayAdapter:
    return DisplayAdapter(name=name, vendor="nvidia", driver_version=driver, problem_code=code)


AMD = DisplayAdapter("AMD Radeon RX 7800 XT", "amd", "32.0.1.1", 0)


@pytest.mark.parametrize(
    ("facts", "code", "action"),
    [
        ({"cuda_available": True, "nvidia_hw": HW}, "ok", None),
        (
            {
                "cuda_available": True,
                "nvidia_hw": HW,
                "compute_error": "CUDA error: no kernel image is available for execution",
            },
            "gpu_unsupported",
            None,
        ),
        (
            {"cuda_available": True, "nvidia_hw": HW, "compute_error": "CUDA error: unknown"},
            "gpu_test_failed",
            "open_url",
        ),
        (
            {"adapters": [_nvidia("Microsoft Basic Display Adapter", "10.0.26100.1")]},
            "driver_missing",
            "open_url",
        ),
        ({"adapters": [_nvidia(code=28)]}, "driver_missing", "open_url"),
        ({"adapters": [_nvidia(code=22)]}, "gpu_disabled", None),
        ({"adapters": [_nvidia(code=14)]}, "restart_required", None),
        ({"adapters": [_nvidia(code=43)]}, "gpu_device_problem", "open_url"),
        ({"adapters": [_nvidia(driver="31.0.15.3623")]}, "driver_outdated", "open_url"),
        # The v0.3.0 installer bug: everything is fine except for a CPU-only PyTorch.
        (
            {"adapters": [AMD, _nvidia()], "nvidia_hw": HW, "torch_cuda_build": None},
            "torch_cpu_build",
            "repair",
        ),
        ({"adapters": [_nvidia()], "nvidia_hw": HW, "visible_devices": "-1"}, "gpu_hidden", None),
        ({"adapters": [_nvidia()], "nvidia_hw": HW}, "cuda_inactive", "open_url"),
        ({"adapters": [AMD]}, "gpu_vendor_unsupported", None),
        ({"adapters": []}, "gpu_none", None),
        ({"adapters": None}, "gpu_unknown", "open_url"),
    ],
)
def test_check_gpu_names_root_cause(facts, code, action) -> None:
    defaults = {
        "adapters": None,
        "nvidia_hw": None,
        "torch_version": "2.14.1",
        "torch_cuda_build": "12.6",
        "cuda_available": False,
    }
    check = check_gpu(**{**defaults, **facts})
    assert (check.code, check.action) == (code, action)
    assert (check.status == "ok") == (code == "ok")
    assert (check.action_url is not None) == (action == "open_url")


def test_parse_display_adapters_handles_single_object_and_virtual_adapters() -> None:
    gpu = {
        "Name": "NVIDIA GeForce RTX 4070 SUPER",
        "DriverVersion": "32.0.16.2140",
        "PNPDeviceID": "PCI\\VEN_10DE&DEV_2783",
        "ConfigManagerErrorCode": 0,
    }
    virtual = {"Name": "Remote Display", "PNPDeviceID": "ROOT\\DISPLAY\\0000"}
    assert [a.vendor for a in parse_display_adapters(json.dumps(gpu))] == ["nvidia"]
    assert len(parse_display_adapters(json.dumps([gpu, virtual]))) == 1
    assert parse_display_adapters("") == []
    assert nvidia_version_from_windows("32.0.16.2140") == "621.40"
    assert nvidia_version_from_windows(None) is None


def test_ffmpeg_and_nvenc_checks() -> None:
    assert check_ffmpeg("ffmpeg", "ffprobe").status == "ok"
    missing = check_ffmpeg(None, "ffprobe")
    assert missing.title == "FFmpeg fehlt" and missing.action == "repair"

    gpu_ok = check_gpu(
        adapters=None,
        nvidia_hw=HW,
        torch_version="2",
        torch_cuda_build="12.6",
        cuda_available=True,
    )
    assert check_nvenc(None, None, gpu_ok) is None
    assert check_nvenc(True, None, gpu_ok).status == "ok"
    assert check_nvenc(False, "driver too old", gpu_ok).code == "nvenc_failed"


def test_auto_device_falls_back_to_cpu_when_gpu_cannot_compute(monkeypatch) -> None:
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device, "cuda_compute_error", lambda: "no kernel image")
    monkeypatch.setattr(device, "_mps_is_available", lambda: False)
    assert device.select_device("auto").backend == "cpu"
