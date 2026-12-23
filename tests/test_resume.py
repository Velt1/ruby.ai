"""Tests for continuing interrupted exports and for the export estimate and speed display."""

import io
import json
import subprocess
from pathlib import Path

import pytest

from ruby_ai import bridge, pipeline
from ruby_ai.config import EnhanceConfig
from ruby_ai.ffmpeg import count_video_packets, probe_encoder_usable, probe_video, require_binary
from ruby_ai.resume import ExportCheckpoint, discard_interrupted, list_interrupted
from ruby_ai.support_report import resource_warnings


def _clip(path: Path, rate: str = "30000/1001") -> None:
    subprocess.run(
        [require_binary("ffmpeg"), "-y", "-v", "error"]
        + ["-f", "lavfi", "-i", f"testsrc2=size=320x480:rate={rate}:duration=7"]
        + ["-f", "lavfi", "-i", "sine=frequency=440:duration=7"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True,
    )


def _frame_hashes(path: Path) -> list[str]:
    proc = subprocess.run(
        [require_binary("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:v", "-vf"]
        + ["scale=16:24:flags=area,format=gray", "-f", "rawvideo", "-"],
        check=True,
        capture_output=True,
    )
    size = 16 * 24
    return [proc.stdout[i : i + size] for i in range(0, len(proc.stdout), size)]


def _pts(path: Path) -> list[float]:
    proc = subprocess.run(
        [require_binary("ffprobe"), "-v", "error", "-select_streams", "v:0"]
        + ["-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return [float(line.strip(",")) for line in proc.stdout.split()]


class _Stop(Exception):
    pass


@pytest.mark.parametrize("codec", ["libx264", "libx265", "prores_ks", "h264_nvenc", "hevc_nvenc"])
def test_interrupted_export_continues_frame_exact(tmp_path: Path, codec: str) -> None:
    if codec.endswith("nvenc") and not probe_encoder_usable(codec)[0]:
        pytest.skip("no NVENC on this machine")
    source = tmp_path / "Mein Clip's.mp4"
    _clip(source)
    config = EnhanceConfig.from_preset(
        "passthrough", max_short_edge=160, x264_preset="veryfast", codec=codec
    )
    suffix = "mov" if codec == "prores_ks" else "mp4"
    plain = tmp_path / f"plain.{suffix}"
    expected = pipeline.enhance_video(source, plain, config, show_progress=False)

    root = tmp_path / "resume"
    out = tmp_path / f"out.{suffix}"

    def checkpoint() -> ExportCheckpoint:
        return ExportCheckpoint(root, source, out, config, meta={"preset": "passthrough"})

    def stop_late(done: int, _total: int | None) -> None:
        if done >= 170:
            raise _Stop

    with pytest.raises(_Stop):
        pipeline.enhance_video(
            source,
            out,
            config,
            show_progress=False,
            on_progress=stop_late,
            checkpoint=checkpoint(),
        )
    assert not out.exists()
    entries = list_interrupted(root)
    assert [e["filename"] for e in entries] == [source.name]
    # A killed encoder leaves a half-written segment behind.
    segments = sorted((root / entries[0]["id"]).glob("seg_*.mov"))
    segments[-1].write_bytes(segments[-1].read_bytes()[:200])

    seen: list[int] = []
    result = pipeline.enhance_video(
        source,
        out,
        config,
        show_progress=False,
        on_progress=lambda done, _total: seen.append(done),
        checkpoint=checkpoint(),
    )
    assert seen[0] >= 50 and seen[-1] == expected.frames_processed
    assert result.frames_processed == expected.frames_processed
    assert count_video_packets(out) == expected.frames_processed
    pts = _pts(out)
    steps = [b - a for a, b in zip(pts, pts[1:], strict=False)]
    assert max(steps) - min(steps) < 0.002 and pts[0] < 0.05
    assert probe_video(out).has_audio
    assert probe_video(out).codec_name == probe_video(plain).codec_name
    for left, right in zip(_frame_hashes(out), _frame_hashes(plain), strict=False):
        assert max(abs(a - b) for a, b in zip(left, right, strict=True)) <= 24
    assert list_interrupted(root) == [] and not any(root.iterdir())


def test_finished_segments_only_need_joining(tmp_path: Path, monkeypatch) -> None:
    source, out = tmp_path / "a.mp4", tmp_path / "b.mp4"
    _clip(source, "30")
    config = EnhanceConfig.from_preset(
        "passthrough", max_short_edge=160, x264_preset="ultrafast"
    )
    finish = ExportCheckpoint.finish

    def fail(_self, _frames) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ExportCheckpoint, "finish", fail)
    checkpoint = ExportCheckpoint(tmp_path / "r", source, out, config, meta={"preset": "x"})
    with pytest.raises(OSError, match="disk full"):
        pipeline.enhance_video(source, out, config, show_progress=False, checkpoint=checkpoint)
    monkeypatch.setattr(ExportCheckpoint, "finish", finish)
    again = ExportCheckpoint(tmp_path / "r", source, out, config, meta={"preset": "x"})
    result = pipeline.enhance_video(source, out, config, show_progress=False, checkpoint=again)
    assert result.frames_processed == count_video_packets(out) == 210


def test_interrupted_list_ignores_changed_input_and_discards_safely(tmp_path: Path) -> None:
    source = tmp_path / "a.mp4"
    source.write_bytes(b"one")
    root = tmp_path / "resume"
    config = EnhanceConfig()
    checkpoint = ExportCheckpoint(root, source, tmp_path / "b.mp4", config, meta={"preset": "x"})
    checkpoint.begin(codec="libx264", hwaccel=None, total_frames=100)
    checkpoint.update(25)
    for index in range(2):
        (checkpoint.directory / f"seg_{index:06d}.mov").write_bytes(b"x")
    entry = list_interrupted(root)[0]
    assert entry["percent"] == 25.0
    (tmp_path / "state.json").write_text("{}")
    discard_interrupted(root, "..")
    assert source.exists()
    source.write_bytes(b"changed")
    assert list_interrupted(root) == []
    discard_interrupted(root, entry["id"])
    assert not checkpoint.directory.exists()


def test_displayed_speed_ignores_loading_and_follows_recent_frames(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(bridge.time, "perf_counter", lambda: clock[0])
    buf = io.StringIO()
    report = bridge._make_progress_callback(
        bridge.BridgeEmitter(buf), job_id="j", stage="enhance"
    )
    clock[0] = 60.0  # Loading the model.
    report(701, 1000)  # Continued export.
    for frame in range(702, 712):
        clock[0] += 25.0
        report(frame, 1000)
    for frame in range(712, 752):
        clock[0] += 1.0
        report(frame, 1000)
    events = [json.loads(line) for line in buf.getvalue().splitlines()]
    assert events[0]["fps"] == 0 and events[0]["eta_sec"] is None
    assert events[1]["fps"] == 0.04
    assert events[-1]["fps"] == pytest.approx(1.0, abs=0.05)
    assert events[-1]["eta_sec"] == pytest.approx(249, abs=15)


def test_resource_warnings_name_the_biggest_programs() -> None:
    assert resource_warnings({"ram_free_gb": 9.0, "on_battery": False}, 8.0) == []
    system = {
        "ram_free_gb": 0.7,
        "ram_total_gb": 16,
        "on_battery": True,
        "memory_top": [{"process": "chrome", "gb": 9.1}],
    }
    warnings = resource_warnings(system, 1.0)
    assert len(warnings) == 3
    assert "chrome (9.1 GB)" in warnings[0]["detail"]
