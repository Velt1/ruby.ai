"""AI transitions: turn the cut between two clips into a generated camera move."""

from __future__ import annotations

import re
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruby_ai.cloud_video import (
    CLOUD_MODELS,
    PRICES_CHECKED_ON,
    CloudError,
    FalClient,
    ModelFailedError,
    SpendingLedger,
    default_ledger,
    download_video,
)
from ruby_ai.ffmpeg import (
    VideoInfo,
    _run_ffmpeg,
    probe_video,
    require_binary,
    resolve_codec,
)

StatusCallback = Callable[[str, str, str | None], None]

_SEAMLESS = (
    "One continuous, seamless shot without any cut. Start exactly on the first image and end "
    "exactly on the last image. Realistic motion blur, consistent lighting."
)

TRANSITION_STYLES: dict[str, tuple[str, str]] = {
    "morph": (
        "Weicher Morph",
        "The scene smoothly transforms into the next scene, shapes and colors flowing into place.",
    ),
    "eye-zoom": (
        "Zoom ins Auge",
        "The camera rapidly pushes in towards the subject's eye, dives through the pupil and "
        "emerges into the next scene.",
    ),
    "fly-through": (
        "Durchflug",
        "A fast FPV drone flight moves forward through the scene, passes through an opening and "
        "arrives in the next scene.",
    ),
    "whip-pan": (
        "Whip Pan",
        "A very fast sideways whip pan with strong motion blur that lands on the next scene.",
    ),
    "crash-zoom": (
        "Crash Zoom",
        "An explosive fast zoom out, then a hard zoom in that lands on the next scene.",
    ),
    "spin": (
        "Drehung",
        "The camera spins quickly around its own axis and settles on the next scene.",
    ),
    "earth-zoom": (
        "Zoom aus dem All",
        "The camera shoots straight up through the clouds, then dives back down into the next "
        "scene.",
    ),
    "particles": (
        "Partikel",
        "The scene dissolves into swirling glowing particles that reassemble into the next scene.",
    ),
    "custom": ("Eigener Text", ""),
}

CANVAS_FORMATS = {"auto": None, "9:16": (9, 16), "16:9": (16, 9), "1:1": (1, 1)}


@dataclass(frozen=True, slots=True)
class TransitionResult:
    output_path: Path
    transition_path: Path
    model_key: str
    width: int
    height: int
    duration: float
    upscaled: bool
    cost_usd: float
    month_usd: float


def catalogue_payload() -> dict[str, Any]:
    """Describe models, styles, and current spending for the desktop UI."""
    return {
        "models": [
            {
                "key": m.key,
                "label": m.label,
                "note": m.note,
                "durations": list(m.durations),
                "usd_per_sec": m.usd_per_sec,
            }
            for m in CLOUD_MODELS.values()
        ],
        "styles": [{"key": key, "label": label} for key, (label, _) in TRANSITION_STYLES.items()],
        "formats": list(CANVAS_FORMATS),
        "prices_checked_on": PRICES_CHECKED_ON,
        "month_usd": default_ledger().month_total(),
    }


def build_prompt(style: str, extra: str) -> str:
    if style not in TRANSITION_STYLES:
        raise ValueError(f"Unbekannter Übergang '{style}'")
    extra = extra.strip()
    if style == "custom" and not extra:
        raise ValueError("Bitte beschreibe den Übergang in eigenen Worten.")
    prompt = " ".join(p for p in (TRANSITION_STYLES[style][1], extra, _SEAMLESS) if p)
    if len(prompt.encode("utf-8")) > 2000:
        raise ValueError("Der Text ist zu lang. Bitte kürzer beschreiben.")
    return prompt


def resolve_canvas(info: VideoInfo, fmt: str, max_short_edge: int = 1080) -> tuple[int, int]:
    """Pick the output size: clip A's shape or a fixed format, at most 1080p."""
    if fmt not in CANVAS_FORMATS:
        raise ValueError(f"Unbekanntes Format '{fmt}'")
    ratio = CANVAS_FORMATS[fmt]
    ratio_w, ratio_h = ratio or (info.display_width, info.display_height)
    short = min(max_short_edge, max(720, min(info.display_width, info.display_height)))
    scale = short / min(ratio_w, ratio_h)
    return round(ratio_w * scale / 2) * 2, round(ratio_h * scale / 2) * 2


def _canvas_filter(info: VideoInfo, width: int, height: int) -> str:
    """Fill the canvas completely (crop instead of black bars) in SDR BT.709."""
    filters = []
    if info.is_hdr:
        tin = "arib-std-b67" if info.color_transfer == "arib-std-b67" else "smpte2084"
        filters.append(
            f"zscale=pin=bt2020:min=bt2020nc:tin={tin}:t=linear:npl=100,"
            "format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv"
        )
    if not info.has_square_pixels:
        filters.append(f"scale={info.display_width}:{info.display_height}:flags=lanczos")
    filters.append("setsar=1")
    filters.append(
        f"scale={width}:{height}:force_original_aspect_ratio=increase:"
        "flags=lanczos+accurate_rnd+full_chroma_int"
    )
    filters.append(f"crop={width}:{height},setsar=1")
    return ",".join(filters)


def _ffmpeg(*args: str) -> list[str]:
    return [require_binary("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", *args]


def extract_boundary_frame(
    info: VideoInfo, at_sec: float, target: Path, width: int, height: int, *, last_before: bool
) -> Path:
    """Save the last frame before `at_sec` (end of clip A) or the first one from it (clip B)."""
    vf = _canvas_filter(info, width, height) + ",scale=out_range=pc,format=yuvj420p"
    target.unlink(missing_ok=True)
    if last_before:
        # Containers may outlast their video track, so widen the window until a frame is found.
        for window in (0.5, 3.0, at_sec):
            start = max(0.0, at_sec - window)
            _run_ffmpeg(
                _ffmpeg(
                    "-ss", f"{start:.3f}", "-t", f"{at_sec - start:.3f}", "-i", str(info.path),
                    "-map", "0:v:0", "-vf", vf, "-q:v", "2", "-update", "1", str(target),
                ),
                "Bild aus Clip A lesen",
            )  # fmt: skip
            if target.is_file():
                return target
    else:
        _run_ffmpeg(
            _ffmpeg(
                "-ss", f"{at_sec:.3f}", "-i", str(info.path), "-map", "0:v:0", "-vf", vf,
                "-frames:v", "1", "-q:v", "2", "-update", "1", str(target),
            ),
            "Bild aus Clip B lesen",
        )  # fmt: skip
    if not target.is_file():
        raise ValueError(f"An dieser Stelle hat „{info.path.name}“ kein Bild.")
    return target


def assemble(
    clip_a: VideoInfo,
    transition: VideoInfo,
    clip_b: VideoInfo,
    output: Path,
    *,
    cut_a: float,
    cut_b: float,
    width: int,
    height: int,
) -> None:
    """Join clip A, the generated transition, and clip B into one social-ready MP4."""
    fps = min(60.0, clip_a.fps_num / clip_a.fps_den)
    fps_text = clip_a.fps_str if fps < 60.0 else "60"
    segments = [
        (clip_a, 0.0, cut_a, clip_a.has_audio),
        (transition, 0.0, transition.duration, False),
        (clip_b, cut_b, clip_b.duration - cut_b, clip_b.has_audio),
    ]
    inputs: list[str] = []
    graph: list[str] = []
    pads = ""
    for i, (info, start, length, use_audio) in enumerate(segments):
        inputs += ["-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(info.path)]
        graph.append(
            f"[{i}:v:0]{_canvas_filter(info, width, height)},fps={fps_text},"
            f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v{i}]"
        )
        if use_audio:
            # Short fades avoid clicks where the clips' sound meets the silent transition.
            fade = (
                f"afade=t=out:st={max(0.0, length - 0.15):.3f}:d=0.15"
                if i == 0
                else "afade=t=in:d=0.15"
            )
            graph.append(
                f"[{i}:a:0]aresample=48000:async=1:first_pts=0,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo,apad,"
                f"atrim=0:{length:.3f},{fade}[a{i}]"
            )
        else:
            graph.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{length:.3f},aformat=fltp[a{i}]")
        pads += f"[v{i}][a{i}]"
    graph.append(f"{pads}concat=n=3:v=1:a=1[v][a]")

    if resolve_codec("auto") == "h264_nvenc":
        encoder = ["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "17", "-b:v", "0"]
    else:
        encoder = ["-c:v", "libx264", "-preset", "medium", "-crf", "16"]
    output.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        _ffmpeg(
            *inputs, "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
            *encoder, "-profile:v", "high", "-c:a", "aac", "-b:a", "192k",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv", "-movflags", "+faststart", str(output),
        ),
        "Zusammenfügen der Clips",
    )  # fmt: skip


def _upscale_locally(raw: VideoInfo, target: Path, short_edge: int) -> VideoInfo | None:
    """Upscale the 720p result on the local GPU; None if that is not possible."""
    from ruby_ai.config import EnhanceConfig
    from ruby_ai.device import select_device
    from ruby_ai.pipeline import enhance_video

    if select_device("auto").backend == "cpu":
        return None
    config = EnhanceConfig.from_preset("upscale-2x", max_short_edge=short_edge, grain=0)
    enhance_video(raw.path, target, config, show_progress=False)
    return probe_video(target)


def _unique_output(clip_a: Path, clip_b: Path, model_key: str) -> Path:
    def short(path: Path) -> str:
        return re.sub(r"[^\w-]+", "_", path.stem)[:40]

    base = f"{short(clip_a)}_zu_{short(clip_b)}_{model_key}"
    candidate = clip_a.with_name(f"{base}.mp4")
    number = 2
    while candidate.exists():
        candidate = clip_a.with_name(f"{base}_{number}.mp4")
        number += 1
    return candidate


def create_transition(
    *,
    api_key: str,
    clip_a: Path,
    clip_b: Path,
    model_key: str,
    style: str,
    extra_prompt: str = "",
    duration: int,
    cut_a: float | None = None,
    cut_b: float = 0.0,
    canvas_format: str = "auto",
    upscale: bool = True,
    monthly_limit_usd: float,
    ledger: SpendingLedger | None = None,
    on_status: StatusCallback,
    on_queued: Callable[[str], None] = lambda _url: None,
) -> TransitionResult:
    """Generate the transition in the cloud and join both clips. Costs money once submitted."""
    model = CLOUD_MODELS.get(model_key)
    if model is None:
        raise ValueError(f"Unbekanntes Modell '{model_key}'")
    if duration not in model.durations:
        raise ValueError(f"{model.label} unterstützt keine Länge von {duration} Sekunden.")
    ledger = ledger or default_ledger()
    prompt = build_prompt(style, extra_prompt)
    client = FalClient(api_key)
    cost = model.cost_usd(duration)
    ledger.ensure_within(monthly_limit_usd, cost)

    # Everything that can fail locally is checked before money is spent.
    info_a, info_b = probe_video(clip_a), probe_video(clip_b)
    end_a = min(cut_a if cut_a is not None else info_a.duration, info_a.duration)
    if end_a < 0.2:
        raise ValueError("Clip A ist bis zum Schnittpunkt zu kurz.")
    if cut_b < 0 or info_b.duration - cut_b < 0.2:
        raise ValueError("Clip B ist ab dem Schnittpunkt zu kurz.")
    width, height = resolve_canvas(info_a, canvas_format)
    output = _unique_output(clip_a, clip_b, model_key)

    with tempfile.TemporaryDirectory(prefix="ruby_transition_") as tmp:
        work = Path(tmp)
        on_status("frames", "Lese die beiden Bilder am Schnitt…", None)
        frames = [
            extract_boundary_frame(
                info_a, end_a, work / "start.jpg", width, height, last_before=True
            ),
            extract_boundary_frame(
                info_b, cut_b, work / "end.jpg", width, height, last_before=False
            ),
        ]
        on_status("upload", "Lade die beiden Bilder zu fal.ai hoch…", None)
        start_url, end_url = (client.upload_jpeg(frame) for frame in frames)
        request = model.build_request(prompt, start_url, end_url, duration, width, height)

        on_status("submit", f"Sende Auftrag an {model.label}…", None)
        entry_id = uuid.uuid4().hex
        # Booked before sending: if the reply gets lost, the request may still be billed.
        ledger.add(entry_id, model_key, cost)
        try:
            queued = client.submit(model.endpoint, request)
        except CloudError:
            ledger.remove(entry_id)
            raise
        except (OSError, ValueError) as exc:
            raise CloudError(
                "Keine Antwort von fal.ai auf den Auftrag. Bitte zuerst auf fal.ai unter "
                "„Requests“ nachsehen, ob er läuft, bevor du es nochmal versuchst."
            ) from exc
        on_queued(str(queued.get("cancel_url") or ""))

        def report(state: str, seconds: int) -> None:
            message = (
                "Wartet in der Schlange von fal.ai…"
                if state == "IN_QUEUE"
                else f"{model.label} erzeugt den Übergang…"
            )
            on_status("generate", message, f"seit {seconds // 60}:{seconds % 60:02d} Minuten")

        try:
            result = client.wait(queued, report)
        except ModelFailedError:
            ledger.remove(entry_id)
            raise
        except CloudError:
            client.cancel(queued)
            raise
        video_url = (result.get("video") or {}).get("url")
        if not video_url:
            raise CloudError(f"{model.label} hat kein Video geliefert. Bitte nochmal versuchen.")

        on_status("download", "Lade den fertigen Übergang…", None)
        # Saved next to the output first, so a paid result survives any later problem.
        raw_path = download_video(video_url, output.with_name(f"{output.stem}_nur_Uebergang.mp4"))
        try:
            raw = middle = probe_video(raw_path)
            short_edge = min(width, height)
            if upscale and min(raw.display_width, raw.display_height) < short_edge:
                on_status("upscale", "Schärfe den Übergang auf deiner Grafikkarte…", None)
                try:
                    middle = _upscale_locally(raw, work / "upscaled.mp4", short_edge) or raw
                except Exception:
                    middle = raw  # Optional polish must never cost the user a paid result.
            on_status("assemble", "Füge alles zu einem Video zusammen…", None)
            assemble(
                info_a, middle, info_b, output, cut_a=end_a, cut_b=cut_b, width=width, height=height
            )
        except Exception as exc:
            raise CloudError(
                f"Der Übergang ist fertig und gespeichert ({raw_path}), aber das Zusammenfügen "
                f"ist fehlgeschlagen: {exc}"
            ) from exc

    return TransitionResult(
        output_path=output,
        transition_path=raw_path,
        model_key=model_key,
        width=width,
        height=height,
        duration=probe_video(output).duration,
        upscaled=middle is not raw,
        cost_usd=cost,
        month_usd=ledger.month_total(),
    )
