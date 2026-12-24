"""Checks before an export: is the PC ready, and how long will each profile take?"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from ruby_ai.config import EnhanceConfig, resolve_target_dimensions
from ruby_ai.support_report import WINDOWS_FACTS, powershell_json, resource_warnings


def check_resources(*, performance: bool = False) -> dict[str, Any]:
    """Return plain-language warnings about memory, power, and VRAM without loading PyTorch.

    The performance mode frees memory first, so that only a remaining shortage is reported.
    """
    from ruby_ai.device import detect_nvidia_free_vram_gb
    from ruby_ai.performance import free_memory

    if performance:
        free_memory()
    system = powershell_json(WINDOWS_FACTS) or {}
    return {"warnings": resource_warnings(system, detect_nvidia_free_vram_gb())}


def _measure_video_fps(source: Path, config: EnhanceConfig, start_sec: float | None) -> float:
    """Time reading, filtering, and saving two seconds of the real video without the AI."""
    from ruby_ai.pipeline import enhance_video

    folder = Path(tempfile.mkdtemp(prefix="ruby-estimate-"))
    try:
        result = enhance_video(
            source,
            folder / ("out.mov" if config.codec == "prores_ks" else "out.mp4"),
            replace(config, model="de-h264", ai_strength=0.0),
            start_sec=start_sec,
            duration_sec=2.0,
            show_progress=False,
        )
        return result.fps
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def estimate_exports(
    source: Path,
    variants: dict[str, EnhanceConfig],
    *,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Measure every distinct model once and derive the export time of each variant."""
    from ruby_ai.ffmpeg import probe_video
    from ruby_ai.models import get_model_spec_scale, is_model_cached
    from ruby_ai.support_report import measure_model

    info = probe_video(source)
    length = info.duration - (start_sec or 0.0)
    if duration_sec is not None:
        length = min(length, duration_sec)
    frames = max(1.0, length * info.fps_num / info.fps_den)
    video_fps = _measure_video_fps(source, next(iter(variants.values())), start_sec)

    measured: dict[tuple[Any, ...], float | None] = {}
    estimates = []
    for key, config in variants.items():
        scale = get_model_spec_scale(config.model)
        width, height = resolve_target_dimensions(
            info.display_width,
            info.display_height,
            config.max_short_edge,
            allow_upscale=scale > 1,
            model_scale=scale,
        )
        size = (max(2, width // scale), max(2, height // scale))
        signature = (config.model, size, config.tile_size, config.pipe_bit_depth)
        if config.ai_strength <= 0.0 and scale == 1:
            fps: float | None = video_fps
        else:
            if signature not in measured:
                # Never start a large download just to show an estimate.
                measured[signature] = (
                    measure_model(config, *size, budget_sec=5.0, observe=False)["fps"]
                    if is_model_cached(config.model)
                    else None
                )
            model_fps = measured[signature]
            fps = min(video_fps, model_fps) if model_fps else None
        estimates.append(
            {
                "preset": key,
                "fps": round(fps, 3) if fps else None,
                "seconds": round(frames / fps) if fps else None,
            }
        )
    return estimates
