"""Interrupted exports: finished video segments on disk that a later run can continue from."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ruby_ai.config import EnhanceConfig
from ruby_ai.ffmpeg import (
    _run_ffmpeg,
    audio_encode_args,
    count_video_packets,
    probe_video,
    require_binary,
)

_FORMAT_VERSION = 1
_MAX_AGE_SEC = 30 * 24 * 3600
_STATE_INTERVAL_SEC = 5.0


def _input_stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


class ExportCheckpoint:
    """Segments and state of one export, identified by its input, settings, and output."""

    def __init__(
        self,
        root: Path,
        input_path: Path,
        output_path: Path,
        config: EnhanceConfig,
        *,
        start_sec: float | None = None,
        duration_sec: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        identity = [
            _FORMAT_VERSION,
            str(input_path.resolve()),
            _input_stamp(input_path),
            str(output_path.resolve()),
            asdict(config),
            start_sec,
            duration_sec,
        ]
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.directory = root / digest[:24]
        self.input_path = input_path
        self.output_path = output_path
        self.config = config
        self.start_sec = start_sec
        self.duration_sec = duration_sec
        self.state: dict[str, Any] = {
            "input_path": str(input_path),
            "input_stamp": _input_stamp(input_path),
            "frames_done": 0,
            "total_frames": None,
            "meta": meta or {},
        }
        self._last_write = 0.0

    def segments(self) -> list[Path]:
        return sorted(self.directory.glob("seg_*.mov"))

    def restore(self) -> int:
        """Load earlier progress and return how many finished frames can be reused."""
        try:
            saved = json.loads((self.directory / "state.json").read_text("utf-8"))
        except (OSError, ValueError):
            self.clear()
            return 0
        self.state["codec"] = saved.get("codec")
        self.state["hwaccel"] = saved.get("hwaccel")
        segments = self.segments()
        with ThreadPoolExecutor(max_workers=6) as pool:
            counts = list(pool.map(count_video_packets, segments))
        frames = 0
        usable = True
        for segment, count in zip(segments, counts, strict=True):
            # The segment that was being written when the export stopped is unreadable.
            usable = usable and count > 0
            if usable:
                frames += count
            else:
                segment.unlink(missing_ok=True)
        if frames == 0:
            self.clear()
        return frames

    def begin(
        self, *, codec: str, hwaccel: str | None, total_frames: int | None, frames_done: int = 0
    ) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state |= {"codec": codec, "hwaccel": hwaccel, "total_frames": total_frames}
        self.state["frames_done"] = frames_done
        self._write_state()
        self._last_write = float("-inf")  # Record the first new frame right away.

    def update(self, frames_done: int) -> None:
        self.state["frames_done"] = frames_done
        if time.monotonic() - self._last_write >= _STATE_INTERVAL_SEC:
            self._write_state()

    def _write_state(self) -> None:
        self._last_write = time.monotonic()
        temporary = self.directory / "state.tmp"
        temporary.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.directory / "state.json")

    def finish(self, frames: int) -> None:
        """Join all segments without re-encoding, add the audio, and drop the checkpoint."""
        listing = self.directory / "segments.txt"
        listing.write_text(
            "".join(f"file '{segment.name}'\n" for segment in self.segments()), encoding="utf-8"
        )
        info = probe_video(self.input_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        args = [require_binary("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error"]
        args += ["-f", "concat", "-safe", "0", "-i", str(listing)]
        # `-shortest` would drop copied video frames, so limit the audio to the video instead.
        args += audio_encode_args(
            info,
            self.config,
            start_sec=self.start_sec,
            duration_sec=frames * info.fps_den / info.fps_num,
        )
        args += ["-c:v", "copy"]
        if str(self.state.get("codec")) in {"hevc_nvenc", "libx265"}:
            args += ["-tag:v", "hvc1"]
        if self.output_path.suffix.lower() in {".mp4", ".mov", ".m4v"}:
            args += ["-movflags", "+faststart"]
        _run_ffmpeg([*args, str(self.output_path)], "Joining the exported segments")
        self.clear()

    def clear(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


def list_interrupted(root: Path) -> list[dict[str, Any]]:
    """Return exports that can still be continued, newest first, and drop very old ones."""
    found: list[tuple[float, dict[str, Any]]] = []
    for state_file in root.glob("*/state.json"):
        try:
            modified = state_file.stat().st_mtime
            state = json.loads(state_file.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if time.time() - modified > _MAX_AGE_SEC:
            shutil.rmtree(state_file.parent, ignore_errors=True)
            continue
        source = Path(str(state.get("input_path")))
        try:
            unchanged = _input_stamp(source) == state.get("input_stamp")
        except OSError:  # For example an unplugged USB drive: keep it for later.
            continue
        if not unchanged or not state.get("frames_done") or not state.get("meta"):
            continue
        if len(list(state_file.parent.glob("seg_*.mov"))) < 2:  # The last one is unfinished.
            continue
        total = state.get("total_frames")
        done = int(state["frames_done"])
        entry = {
            "id": state_file.parent.name,
            "filename": source.name,
            "percent": round(min(100.0, done / total * 100), 1) if total else None,
            "payload": state["meta"],
        }
        found.append((modified, entry))
    return [entry for _, entry in sorted(found, key=lambda item: item[0], reverse=True)]


def discard_interrupted(root: Path, checkpoint_id: str) -> None:
    """Delete one checkpoint; the id must name a direct child of the resume folder."""
    target = root / checkpoint_id
    if re.fullmatch(r"[0-9a-f]{24}", checkpoint_id) and (target / "state.json").is_file():
        shutil.rmtree(target)


def checkpoint_progress(
    checkpoint: ExportCheckpoint, on_progress: Callable[[int, int | None], None] | None
) -> Callable[[int, int | None], None]:
    def report(done: int, total: int | None) -> None:
        checkpoint.update(done)
        if on_progress is not None:
            on_progress(done, total)

    return report
